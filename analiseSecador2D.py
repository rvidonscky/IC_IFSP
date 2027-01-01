import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import CoolProp.CoolProp as CP

from devito import Grid, SpaceDimension, SubDomain
from devito import TimeFunction, Function
from devito import Eq, Operator
from devito import exp, Min, Max, configuration

pd.set_option("display.precision", 3)
configuration["log-level"] = "WARNING"


# ==============================================================================
# 1. PARÂMETROS BASE DA CÂMARA DE SECAGEM E DO ALIMENTO
# ==============================================================================
CFG_SECAGEM = dict(
    # --- tempo e malha 2D da fatia ---
    t0=9 * 3600,              # s (início da secagem)
    tn=19 * 3600,             # s (fim da secagem)
    dt=0.04,                  # s (passo explícito; verificar_estabilidade valida CFL/Fo 2D)
    nr=12,                    # nós na direção radial r ∈ [0, R_mat]
    nb=5,                     # nós na meia-espessura axial y ∈ [0, b_mat]
    reg_s=60.0,               # intervalo de registro (s)

    # --- geometria 2D da fatia ---
    GEOMETRIA_2D="cilindrica",   # "cilindrica" (r, y axissimétrico) ou "cartesiana" (x, y)
    BORDA_LATERAL_EXPOSTA=True,  # True: troca calor/massa também na borda r = R_mat
    L_mat=0.033,                 # m: diâmetro da fatia (33 mm)
    R_mat=0.0165,                # m: raio da fatia (L_mat / 2)
    b_mat=1.3e-3,                # m: meia-espessura (fatia de 2,6 mm, duas faces expostas)

    # --- condições do ar na câmara (podem ser sobrescritas por DADOS_SECAO_5) ---
    ro_a=1.09,                # kg/m³
    A_cam=0.0375,             # m² (usado apenas se V_cam=None e m_dot informado)
    m_dot=0.016,              # kg/s
    V_cam=None,               # m/s (se None, calcula m_dot / (ro_a * A_cam))
    T_am=308.15,              # K (35 °C, referência para umidade absoluta se RH_AR=None)
    phi_amb=0.40,             # UR ambiente (usada se RH_AR=None e RH_AR_SERIE=None)
    AR_MATERIAL_C=None,       # °C (se escalar constante, sobrepõe T_AR_SERIE)
    RH_AR=None,               # fração [0..1] (se escalar constante, sobrepõe RH_AR_SERIE)
    T_AR_SERIE=None,          # tupla (horas, T_ar_C) vinda da Seção 5 / coletor
    RH_AR_SERIE=None,         # tupla (horas, RH_ar) opcional vinda da Seção 5
    PROPS_AR="artigo",        # "artigo" (k_a=0.025, c_a=1005) ou "coolprop"
    T_prop=308.15,            # K (temperatura de avaliação das propriedades do ar)

    # --- propriedades e seletores validados do alimento ---
    MATERIAL="energia",       # "energia" (fluxo acoplado J) ou "artigo" (Robin literal)
    M0=3.5,                   # umidade inicial (kg/kg b.s.)
    Me=0.23,                  # umidade de equilíbrio (kg/kg b.s.)
    T0_mat_C=35.0,            # °C (temperatura inicial da fatia)
    ro_d=960.0,               # kg/m³
    ro_w=1000.0,              # kg/m³
    PROP="wb",                # "wb" (Siebel & Sweat em % b.u.) ou "kJ"
    INVENTARIO="rho_s0",      # F1: "rho_s0" = rho_m0/(1 + M0) ou "rho_d"
    ISOTERMA="henderson",     # F4: "henderson" ou "linear"
    D="kh",                   # "kh", "hatami_fig9" ou "eq23"
    D_TEMP="ar",              # "ar" (D indexado por T_ar) ou "material" (D local em T_m)
    D_va=2.6e-5,              # m²/s (difusividade vapor-ar)
    HM="ar",                  # "ar" ou "material" (usado se MATERIAL == "artigo")
    F_LAT=0.0,                # fator latente (usado se MATERIAL == "artigo")
    REG_TURB=3000.0,          # Re de transição na Eq. 32
    F_INJ=0.0,                # fração de radiação extra na superfície (se aplicável)
    I_SERIE=None,             # tupla (horas, I_t) opcional se F_INJ > 0
)


# ==============================================================================
# 2. DADOS DE ENTRADA DA SEÇÃO 5 (SUBSTITUIR PELOS VALORES EXATOS DA SEÇÃO 5)
# ==============================================================================
DADOS_SECAO_5 = dict(
    # Seletores consolidados na Seção 5 ("Peso de cada correção")
    INVENTARIO="rho_s0",      # F1
    b_mat=1.3e-3,             # F2 (meia-espessura com duas faces expostas)
    L_mat=0.033,              # F3 (comprimento característico = diâmetro da fatia)
    R_mat=0.0165,             # raio da fatia para o domínio 2D
    ISOTERMA="henderson",     # F4
    D="kh",                   # lei de difusividade selecionada na Seção 5
    D_TEMP="ar",              # temperatura de referência de D ("ar" ou "material")
    PROP="wb",
    MATERIAL="energia",

    # Condições do ar de secagem resultantes da Seção 5:
    # Exemplo: série temporal (horas, T_ar_C) da saída do coletor para m_dot = 0.016 kg/s
    V_cam=0.4,                # m/s (0.4, 1.0 ou 2.0 m/s)
    T_AR_SERIE=(
        np.array([9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0]),
        np.array([35.0, 48.5, 56.2, 60.8, 62.5, 61.4, 57.8, 52.0, 45.2, 39.0, 35.0]),
    ),
    RH_AR_SERIE=None,         # None mantém umidade absoluta constante a partir de T_am e phi_amb
)


# ==============================================================================
# 3. PROPRIEDADES TERMOFÍSICAS, ISOTERMA E COEFICIENTES NA CÂMARA
# ==============================================================================
R_VAPOR = 461.5       # J/(kg K)
HENDERSON_K = 0.5195
HENDERSON_N = 4.321


def rho_saturacao(T):
    """Densidade do vapor saturado (kg/m³) — Magnus (simbólico Devito)."""
    Tc = T - 273.15
    return 610.94 * exp(17.625 * Tc / (Tc + 243.04)) / (R_VAPOR * T)


def rho_saturacao_np(T):
    """Densidade do vapor saturado (kg/m³) — versão NumPy."""
    Tc = T - 273.15
    return 610.94 * np.exp(17.625 * Tc / (Tc + 243.04)) / (R_VAPOR * T)


def atividade_agua_henderson(M, T):
    """Isoterma de Henderson: −ln(1 − a_w) = k·T·M^n (simbólico Devito)."""
    M_pos = Max(M, 1e-6)
    return 1 - exp(-HENDERSON_K * T * M_pos**HENDERSON_N)


def atividade_agua_henderson_np(M, T):
    """Isoterma de Henderson — versão NumPy."""
    M_pos = np.maximum(M, 1e-6)
    return 1 - np.exp(-HENDERSON_K * T * M_pos**HENDERSON_N)


def umidade_base_umida(M):
    """Converte umidade em base seca M (kg/kg) para % base úmida."""
    return 100.0 * M / (1 + M)


def calor_especifico_material(M, cfg):
    """Calor específico C_m (J/kg K)."""
    if cfg["PROP"] == "wb":
        return 4186.8 * (0.008 * umidade_base_umida(M) + 0.20)
    return 1000.0 * (0.008 * M + 0.20)


def condutividade_material(M, cfg):
    """Condutividade térmica k_m (W/m K)."""
    if cfg["PROP"] == "wb":
        return 0.00493 * umidade_base_umida(M) + 0.148
    return 0.00493 * M + 0.148


def densidade_material(M, cfg):
    """Densidade aparente ρ_m(M) (kg/m³) — Eq. 25."""
    f = cfg["ro_d"] / cfg["ro_w"]
    return cfg["ro_d"] * (1 + M) / (1 + f * M)


def densidade_solido(cfg):
    """Densidade de sólido seco por volume de referência ρ_s (kg/m³)."""
    if cfg["INVENTARIO"] == "rho_d":
        return cfg["ro_d"]
    rho_m0 = densidade_material(cfg["M0"], cfg)
    return rho_m0 / (1 + cfg["M0"])


def difusividade_parametros(cfg):
    """Parâmetros (D_r, D_e) da lei de Arrhenius D = D_r·exp(−D_e/T)."""
    if cfg["D"] == "kh":
        return 3.41e-4, 4706.0
    if cfg["D"] == "hatami_fig9":
        return 3.94e-6, 2870.0
    return 1.36e-7, 1610.0


def entalpia_vaporizacao():
    """Entalpia latente de vaporização da água h_fg (J/kg) a 50 °C."""
    h_v = CP.PropsSI("H", "T", 323.15, "Q", 1, "Water")
    h_l = CP.PropsSI("H", "T", 323.15, "Q", 0, "Water")
    return h_v - h_l


def propriedades_ar(cfg):
    """Retorna (μ, k_a, c_a) do ar na câmara."""
    T = cfg["T_prop"]
    mu = CP.PropsSI("V", "T", T, "P", 101325, "Air")
    if cfg["PROPS_AR"] == "artigo":
        k_a = 0.025
        c_a = 1005.0
    else:
        k_a = CP.PropsSI("L", "T", T, "P", 101325, "Air")
        c_a = CP.PropsSI("C", "T", T, "P", 101325, "Air")
    return mu, k_a, c_a


def sherwood_eq32(Re, Sc, cfg):
    """Correlação de Sherwood da Eq. 32."""
    if Re < cfg["REG_TURB"]:
        return 0.332 * Re**0.5 * Sc**0.33
    return 0.0296 * Re**0.8 * Sc**(1 / 3)


def coeficientes_camara(cfg):
    """Coeficientes convectivos de calor (h_ma) e massa (h_m) na câmara de secagem."""
    mu, k_a, c_a = propriedades_ar(cfg)
    ro_a = cfg["ro_a"]
    Pr = c_a * mu / k_a

    if cfg.get("V_cam") is not None:
        V = cfg["V_cam"]
    else:
        V = cfg["m_dot"] / (ro_a * cfg["A_cam"])

    L_m = cfg["L_mat"]
    Re_m = ro_a * V * L_m / mu
    Nu_m = 0.37 * Re_m**0.6  # Eq. 33
    h_ma = Nu_m * k_a / L_m

    D_r, D_e = difusividade_parametros(cfg)
    D0 = D_r * math.exp(-D_e / 308.15)

    if cfg["MATERIAL"] == "energia":
        Sc = mu / ro_a / cfg["D_va"]
        Sh = Nu_m * (Sc / Pr)**(1 / 3)  # analogia de Chilton-Colburn
        h_m = Sh * cfg["D_va"] / L_m
    else:
        D_ref = cfg["D_va"] if cfg["HM"] == "ar" else D0
        Sc = mu / ro_a / D_ref
        Sh = sherwood_eq32(Re_m, Sc, cfg)
        h_m = Sh * D_ref / L_m

    return dict(
        mu=mu, k_a=k_a, c_a=c_a, Pr=Pr,
        V=V, Re_m=Re_m, Nu_m=Nu_m, h_ma=h_ma,
        Sc=Sc, Sh=Sh, h_m=h_m, D0=D0,
        Bi_m=h_m * cfg["b_mat"] / D0,
        h_fg=entalpia_vaporizacao(),
    )


def preparar_series_ar(segundos, cfg):
    """Constrói séries temporais T_ar(t) [K] e rho_v_inf(t) [kg/m³] a partir da entrada."""
    horas = segundos / 3600.0

    if cfg.get("AR_MATERIAL_C") is not None:
        T_ar_serie = np.full_like(segundos, cfg["AR_MATERIAL_C"] + 273.15, dtype=np.float64)
    elif cfg.get("T_AR_SERIE") is not None:
        h_in, T_in_C = cfg["T_AR_SERIE"]
        T_ar_serie = np.interp(horas, h_in, T_in_C) + 273.15
    else:
        T_ar_serie = np.full_like(segundos, cfg["T_am"], dtype=np.float64)

    if cfg.get("RH_AR") is not None:
        rho_v_serie = cfg["RH_AR"] * rho_saturacao_np(T_ar_serie)
    elif cfg.get("RH_AR_SERIE") is not None:
        h_rh, rh_in = cfg["RH_AR_SERIE"]
        rh_interp = np.interp(horas, h_rh, rh_in)
        rho_v_serie = rh_interp * rho_saturacao_np(T_ar_serie)
    else:
        # Ar ambiente aquecido no coletor sem adição de umidade: umidade absoluta constante
        rho_v_val = cfg["phi_amb"] * rho_saturacao_np(cfg["T_am"])
        rho_v_serie = np.full_like(segundos, rho_v_val, dtype=np.float64)

    return T_ar_serie, rho_v_serie


# ==============================================================================
# 4. ESTABILIDADE DO ESQUEMA EXPLÍCITO 2D
# ==============================================================================
def verificar_estabilidade_2d(cfg, coef, T_ar_max):
    """Verifica números de Fourier e condição de meia-célula no canto exposto em 2D."""
    dt = cfg["dt"]
    dr = cfg["R_mat"] / (cfg["nr"] - 1)
    dy = cfg["b_mat"] / (cfg["nb"] - 1)

    M_faixa = np.linspace(0.15, cfg["M0"], 200)
    D_r, D_e = difusividade_parametros(cfg)
    T_ref_max = max(float(T_ar_max), cfg["T0_mat_C"] + 273.15, 345.0)
    D_max = D_r * math.exp(-D_e / T_ref_max)

    Fo_M_r = D_max * dt / dr**2
    Fo_M_y = D_max * dt / dy**2
    fator_centro = 4.0 if cfg["GEOMETRIA_2D"] == "cilindrica" else 2.0

    k_m = condutividade_material(M_faixa, cfg)
    rho_s = densidade_solido(cfg)

    if cfg["MATERIAL"] == "energia":
        C_vol = rho_s * (1 + M_faixa) * calor_especifico_material(M_faixa, cfg)
    else:
        C_vol = densidade_material(M_faixa, cfg) * calor_especifico_material(M_faixa, cfg)

    alpha_T_max = np.max(k_m / C_vol)
    Fo_T_r = alpha_T_max * dt / dr**2
    Fo_T_y = alpha_T_max * dt / dy**2

    # Comprimento efetivo do volume de controle na borda lateral
    if cfg["GEOMETRIA_2D"] == "cilindrica":
        dr_borda = 0.5 * dr * (cfg["R_mat"] - 0.25 * dr) / cfg["R_mat"]
    else:
        dr_borda = 0.5 * dr

    inv_L_conv = (1.0 / (0.5 * dy)) + ((1.0 / dr_borda) if cfg["BORDA_LATERAL_EXPOSTA"] else 0.0)

    numeros = {
        "Fo umidade 2D centro (< 0,5)": 0.5 * fator_centro * Fo_M_r + Fo_M_y,
        "Fo temperatura 2D centro (< 0,5)": 0.5 * fator_centro * Fo_T_r + Fo_T_y,
    }

    if cfg["MATERIAL"] == "energia":
        drho_dT = rho_saturacao_np(T_ref_max + 0.5) - rho_saturacao_np(T_ref_max - 0.5)
        if cfg["ISOTERMA"] == "henderson":
            aw = atividade_agua_henderson_np(M_faixa, T_ref_max)
        else:
            aw = np.clip(
                cfg["phi_amb"] + (1 - cfg["phi_amb"]) * (M_faixa - cfg["Me"]) / (cfg["M0"] - cfg["Me"]),
                0, 1,
            )
        daw_dM = np.abs(np.gradient(aw, M_faixa))
        dJ_dM = coef["h_m"] * rho_saturacao_np(T_ref_max) * daw_dM
        dJ_dT = coef["h_m"] * aw * drho_dT

        Fo_T_M_2d = (k_m / C_vol) * dt * (1.0 / dr**2 + 1.0 / dy**2)
        perdas_T = coef["h_ma"] + coef["h_fg"] * dJ_dT

        numeros["canto exposto T 2D (< 1)"] = np.max(2 * Fo_T_M_2d + dt * perdas_T * inv_L_conv / C_vol)
        numeros["canto exposto M 2D (< 1)"] = 2 * (Fo_M_r + Fo_M_y) + dt * np.max(dJ_dM) * inv_L_conv / rho_s
    else:
        numeros["canto exposto T 2D (< 1)"] = 2 * (Fo_T_r + Fo_T_y)

    violados = {
        nome: round(float(val), 4)
        for nome, val in numeros.items()
        if val >= (1.0 if "< 1" in nome else 0.5)
    }
    if violados:
        raise ValueError(f"Esquema 2D instável: {violados}. Reduza dt ou ajuste nr/nb.")

    return numeros


# ==============================================================================
# 5. MALHA 2D, SUBDOMÍNIOS, EQUAÇÕES CONSERVATIVAS E INTEGRADOR (DEVITO)
# ==============================================================================
class SubRegiao2D(SubDomain):
    """Subdomínio retangular genérico para partição exata da malha 2D (r, y)."""
    def __init__(self, nome, spec_r, spec_y, **kwargs):
        self.name = nome
        self._spec_r = spec_r
        self._spec_y = spec_y
        super().__init__(**kwargs)

    def define(self, dimensions):
        r, y = dimensions
        return {r: self._spec_r, y: self._spec_y}


def criar_malha_2d_e_campos(cfg):
    """Cria a malha 2D (r, y), subdomínios de contorno e campos U e T_m."""
    r = SpaceDimension("r")
    y = SpaceDimension("y")

    grid_mat = Grid(
        shape=(cfg["nr"], cfg["nb"]),
        extent=(cfg["R_mat"], cfg["b_mat"]),
        dimensions=(r, y),
        dtype=np.float64,
    )

    campos = dict(
        U=TimeFunction(name="U", grid=grid_mat, space_order=2),
        Tm=TimeFunction(name="T_m", grid=grid_mat, space_order=2),
    )

    campos["U"].data_with_halo[:] = cfg["M0"]
    campos["Tm"].data_with_halo[:] = cfg["T0_mat_C"] + 273.15

    # Coordenada radial discreta r_i armazenada em Function 1D para indexação segura no C
    r_coord = Function(name="r_coord", grid=grid_mat, dimensions=(r,), shape=(cfg["nr"],), dtype=np.float64)
    r_coord.data[:] = np.linspace(0.0, cfg["R_mat"], cfg["nr"])

    subdominios = {
        ("meio", "meio"): SubRegiao2D("interno_2d", ("middle", 1, 1), ("middle", 1, 1), grid=grid_mat),
        ("esq", "meio"):  SubRegiao2D("centro_int", ("left", 1),      ("middle", 1, 1), grid=grid_mat),
        ("dir", "meio"):  SubRegiao2D("borda_int",  ("right", 1),     ("middle", 1, 1), grid=grid_mat),
        ("meio", "esq"):  SubRegiao2D("base_int",   ("middle", 1, 1), ("left", 1),      grid=grid_mat),
        ("meio", "dir"):  SubRegiao2D("sup_int",    ("middle", 1, 1), ("right", 1),     grid=grid_mat),
        ("esq", "esq"):   SubRegiao2D("canto_00",   ("left", 1),      ("left", 1),      grid=grid_mat),
        ("esq", "dir"):   SubRegiao2D("canto_0b",   ("left", 1),      ("right", 1),     grid=grid_mat),
        ("dir", "esq"):   SubRegiao2D("canto_R0",   ("right", 1),     ("left", 1),      grid=grid_mat),
        ("dir", "dir"):   SubRegiao2D("canto_Rb",   ("right", 1),     ("right", 1),     grid=grid_mat),
    }

    malha = dict(
        grid_mat=grid_mat,
        r=r,
        y=y,
        t=grid_mat.stepping_dim,
        time=grid_mat.time_dim,
        r_coord=r_coord,
        subdominios=subdominios,
    )
    return malha, campos


def equacoes_alimento_2d(cfg, coef, malha, campos, T_ar_fn, rho_v_fn, q_extra=0):
    """Equações 2D conservativas de transferência de massa (U) e calor (T_m) na fatia."""
    U = campos["U"]
    Tm = campos["Tm"]
    t = U.dimensions[0]
    dts = malha["time"].spacing
    r = malha["r"]
    y = malha["y"]
    dr, dy = malha["grid_mat"].spacing
    r_coord = malha["r_coord"]

    h_fg = coef["h_fg"]
    h_ma = coef["h_ma"]
    h_m = coef["h_m"]
    rho_s = densidade_solido(cfg)
    D_r, D_e = difusividade_parametros(cfg)
    cilindrica = (cfg["GEOMETRIA_2D"] == "cilindrica")
    borda_exposta = bool(cfg["BORDA_LATERAL_EXPOSTA"])
    R_mat = cfg["R_mat"]

    def difusividade(T_loc):
        if cfg["D_TEMP"] == "ar":
            return D_r * exp(-D_e / T_ar_fn)
        return D_r * exp(-D_e / T_loc)

    def capacidade(M):
        if cfg["MATERIAL"] == "energia":
            return rho_s * (1 + M) * calor_especifico_material(M, cfg)
        return densidade_material(M, cfg) * calor_especifico_material(M, cfg)

    def fluxo_U_r(shift):
        Dm = 0.5 * (difusividade(Tm[t, r, y]) + difusividade(Tm[t, r + shift, y]))
        return Dm * (U[t, r + shift, y] - U[t, r, y]) / dr if shift == 1 else Dm * (U[t, r, y] - U[t, r - 1, y]) / dr

    def fluxo_T_r(shift):
        km = 0.5 * (condutividade_material(U[t, r, y], cfg) + condutividade_material(U[t, r + shift, y], cfg))
        return km * (Tm[t, r + shift, y] - Tm[t, r, y]) / dr if shift == 1 else km * (Tm[t, r, y] - Tm[t, r - 1, y]) / dr

    def fluxo_U_y(shift):
        Dm = 0.5 * (difusividade(Tm[t, r, y]) + difusividade(Tm[t, r, y + shift]))
        return Dm * (U[t, r, y + shift] - U[t, r, y]) / dy if shift == 1 else Dm * (U[t, r, y] - U[t, r, y - 1]) / dy

    def fluxo_T_y(shift):
        km = 0.5 * (condutividade_material(U[t, r, y], cfg) + condutividade_material(U[t, r, y + shift], cfg))
        return km * (Tm[t, r, y + shift] - Tm[t, r, y]) / dy if shift == 1 else km * (Tm[t, r, y] - Tm[t, r, y - 1]) / dy

    def fluxo_superficie(M_s, T_s):
        if cfg["ISOTERMA"] == "henderson":
            a_w = atividade_agua_henderson(M_s, T_s)
        else:
            linear = cfg["phi_amb"] + (1 - cfg["phi_amb"]) * (M_s - cfg["Me"]) / (cfg["M0"] - cfg["Me"])
            a_w = Min(1.0, Max(0.0, linear))
        return h_m * (a_w * rho_saturacao(T_s) - rho_v_fn)

    equacoes = []

    for (modo_r, modo_y), sub in malha["subdominios"].items():
        M_c = U[t, r, y]
        T_c = Tm[t, r, y]
        cap_c = capacidade(M_c)

        # --- Termo difusivo radial e fator geométrico de contorno lateral ---
        if modo_r == "esq":  # r = 0 (simetria / eixo central)
            fator_r = 4.0 / dr if cilindrica else 2.0 / dr
            div_U_r = fator_r * fluxo_U_r(1)
            div_T_r = fator_r * fluxo_T_r(1)
            fator_sup_r = 0.0
        elif modo_r == "meio":
            if cilindrica:
                rc = r_coord[r]
                rp = rc + 0.5 * dr
                rm = rc - 0.5 * dr
                div_U_r = (rp * fluxo_U_r(1) - rm * fluxo_U_r(-1)) / (rc * dr)
                div_T_r = (rp * fluxo_T_r(1) - rm * fluxo_T_r(-1)) / (rc * dr)
            else:
                div_U_r = (fluxo_U_r(1) - fluxo_U_r(-1)) / dr
                div_T_r = (fluxo_T_r(1) - fluxo_T_r(-1)) / dr
            fator_sup_r = 0.0
        else:  # modo_r == "dir" (r = R_mat)
            if cilindrica:
                rm = R_mat - 0.5 * dr
                denom_r = dr * (R_mat - 0.25 * dr)
                div_U_r = -2.0 * rm * fluxo_U_r(-1) / denom_r
                div_T_r = -2.0 * rm * fluxo_T_r(-1) / denom_r
                fator_sup_r = (2.0 * R_mat / denom_r) if borda_exposta else 0.0
            else:
                div_U_r = -2.0 * fluxo_U_r(-1) / dr
                div_T_r = -2.0 * fluxo_T_r(-1) / dr
                fator_sup_r = (2.0 / dr) if borda_exposta else 0.0

        # --- Termo difusivo axial e fator geométrico de contorno superior ---
        if modo_y == "esq":  # y = 0 (plano de simetria ou bandeja isolada)
            div_U_y = (2.0 / dy) * fluxo_U_y(1)
            div_T_y = (2.0 / dy) * fluxo_T_y(1)
            fator_sup_y = 0.0
        elif modo_y == "meio":
            div_U_y = (fluxo_U_y(1) - fluxo_U_y(-1)) / dy
            div_T_y = (fluxo_T_y(1) - fluxo_T_y(-1)) / dy
            fator_sup_y = 0.0
        else:  # modo_y == "dir" (y = b_mat, superfície superior exposta)
            div_U_y = -(2.0 / dy) * fluxo_U_y(-1)
            div_T_y = -(2.0 / dy) * fluxo_T_y(-1)
            fator_sup_y = 2.0 / dy

        fator_sup_total = fator_sup_r + fator_sup_y

        if cfg["MATERIAL"] == "energia":
            if fator_sup_total > 0:
                J = fluxo_superficie(M_c, T_c)
                fonte_U = -fator_sup_total * (J / rho_s)
                fonte_T = fator_sup_total * (h_ma * (T_ar_fn - T_c) - J * h_fg + q_extra) / cap_c
            else:
                fonte_U = 0.0
                fonte_T = 0.0

            eq_U = Eq(U[t + 1, r, y], M_c + dts * (div_U_r + div_U_y) + dts * fonte_U, subdomain=sub)
            eq_T = Eq(Tm[t + 1, r, y], T_c + dts * (div_T_r + div_T_y) / cap_c + dts * fonte_T, subdomain=sub)
        else:
            if fator_sup_total > 0:
                M_novo = (M_c + dts * (div_U_r + div_U_y + fator_sup_total * h_m * cfg["Me"])) / (
                    1.0 + dts * fator_sup_total * h_m
                )
                q_lat = cfg["F_LAT"] * rho_s * h_m * (M_novo - cfg["Me"]) * h_fg
                beta = dts * fator_sup_total / cap_c
                num_T = T_c + dts * (div_T_r + div_T_y) / cap_c + beta * (h_ma * T_ar_fn - q_lat + q_extra)
                eq_U = Eq(U[t + 1, r, y], M_novo, subdomain=sub)
                eq_T = Eq(Tm[t + 1, r, y], num_T / (1.0 + beta * h_ma), subdomain=sub)
            else:
                eq_U = Eq(U[t + 1, r, y], M_c + dts * (div_U_r + div_U_y), subdomain=sub)
                eq_T = Eq(Tm[t + 1, r, y], T_c + dts * (div_T_r + div_T_y) / cap_c, subdomain=sub)

        equacoes.extend([eq_U, eq_T])

    return equacoes


def integrar_2d(op, campos, cfg, T_ar_serie, rho_v_serie):
    """Avança no tempo e registra os perfis 2D U(r, y) e T_m(r, y) a cada reg_s segundos."""
    dt = cfg["dt"]
    nt = int(round((cfg["tn"] - cfg["t0"]) / dt))
    passo = int(round(cfg["reg_s"] / dt))
    nreg = nt // passo + 1

    R = dict(
        t=np.zeros(nreg),
        U=np.zeros((nreg, cfg["nr"], cfg["nb"])),
        Tm=np.zeros((nreg, cfg["nr"], cfg["nb"])),
        T_ar=T_ar_serie[::passo][:nreg],
        rho_v_ar=rho_v_serie[::passo][:nreg],
    )

    def registrar(n, k):
        s = n % 2
        R["t"][k] = cfg["t0"] + n * dt
        R["U"][k] = campos["U"].data[s].copy()
        R["Tm"][k] = campos["Tm"].data[s].copy()

    registrar(0, 0)
    n = 0

    for k in range(1, nreg):
        n_novo = min(k * passo, nt)
        op.apply(time_m=n, time_M=n_novo - 1, dt=dt)
        n = n_novo
        registrar(n, k)

        finito = np.isfinite(R["U"][k]).all() and np.isfinite(R["Tm"][k]).all()
        umidade_ok = finito and R["U"][k].min() >= 0.0

        if not finito:
            R["situacao"] = f"divergiu (NaN) às {R['t'][k] / 3600:.2f} h"
        elif not umidade_ok:
            R["situacao"] = f"interrompida: M < 0 às {R['t'][k] / 3600:.2f} h"

        if not umidade_ok:
            for chave in ("t", "U", "Tm", "T_ar", "rho_v_ar"):
                R[chave] = R[chave][:k + 1]
            break

    if "situacao" not in R:
        R["situacao"] = "ok"

    return R


def simular_secagem_2d(cfg_base, dados_sec5=None, **alteracoes):
    """Executa a simulação 2D exclusiva da secagem do alimento."""
    cfg = dict(cfg_base)
    if dados_sec5 is not None:
        cfg.update(dados_sec5)
    cfg.update(alteracoes)

    nt = int(round((cfg["tn"] - cfg["t0"]) / cfg["dt"]))
    segundos = np.linspace(cfg["t0"], cfg["tn"], nt + 1)

    T_ar_serie, rho_v_serie = preparar_series_ar(segundos, cfg)
    coef = coeficientes_camara(cfg)
    estab = verificar_estabilidade_2d(cfg, coef, T_ar_serie.max())

    malha, campos = criar_malha_2d_e_campos(cfg)
    time_dim = malha["time"]

    T_ar_fn = Function(name="T_ar_fn", dimensions=(time_dim,), shape=(nt + 1,), dtype=np.float64)
    T_ar_fn.data[:] = T_ar_serie

    rho_v_fn = Function(name="rho_v_fn", dimensions=(time_dim,), shape=(nt + 1,), dtype=np.float64)
    rho_v_fn.data[:] = rho_v_serie

    if cfg.get("F_INJ", 0.0) and cfg.get("I_SERIE") is not None:
        h_i, I_vals = cfg["I_SERIE"]
        I_fn = Function(name="I_fn", dimensions=(time_dim,), shape=(nt + 1,), dtype=np.float64)
        I_fn.data[:] = np.interp(segundos / 3600.0, h_i, I_vals)
        q_extra = cfg["F_INJ"] * I_fn
    else:
        q_extra = 0.0

    eqs = equacoes_alimento_2d(cfg, coef, malha, campos, T_ar_fn, rho_v_fn, q_extra=q_extra)
    op = Operator(eqs)

    R = integrar_2d(op, campos, cfg, T_ar_serie, rho_v_serie)
    R["cfg"] = cfg
    R["coef"] = coef
    R["estab"] = estab
    return R


# ==============================================================================
# 6. PÓS-PROCESSAMENTO, BALANÇO DE MASSA 2D E VISUALIZAÇÃO
# ==============================================================================
def pesos_volumes_finitos_2d(cfg):
    """Pesos espaciais (w_r, w_y) exatos dos volumes de controle 2D."""
    nr, nb = cfg["nr"], cfg["nb"]
    R_mat, b_mat = cfg["R_mat"], cfg["b_mat"]
    dr = R_mat / (nr - 1)
    dy = b_mat / (nb - 1)
    r = np.linspace(0.0, R_mat, nr)

    w_y = np.full(nb, dy)
    w_y[0] = 0.5 * dy
    w_y[-1] = 0.5 * dy

    if cfg["GEOMETRIA_2D"] == "cilindrica":
        w_r = 2.0 * np.pi * r * dr
        w_r[0] = 0.25 * np.pi * dr**2
        w_r[-1] = np.pi * dr * (R_mat - 0.25 * dr)
        area_lateral = 2.0 * np.pi * R_mat * w_y
    else:
        w_r = np.full(nr, dr)
        w_r[0] = 0.5 * dr
        w_r[-1] = 0.5 * dr
        area_lateral = w_y.copy()

    return w_r, w_y, area_lateral


def tempo_min(R):
    return (R["t"] - R["t"][0]) / 60.0


def hora(R):
    return R["t"] / 3600.0


def umidade_media_2d(R):
    """Umidade média volumétrica M(t) na fatia 2D (kg/kg b.s.)."""
    w_r, w_y, _ = pesos_volumes_finitos_2d(R["cfg"])
    W = np.outer(w_r, w_y)
    return np.tensordot(R["U"], W, axes=([1, 2], [0, 1])) / W.sum()


def temperatura_media_2d(R):
    """Temperatura média volumétrica T_m(t) na fatia 2D (K)."""
    w_r, w_y, _ = pesos_volumes_finitos_2d(R["cfg"])
    W = np.outer(w_r, w_y)
    return np.tensordot(R["Tm"], W, axes=([1, 2], [0, 1])) / W.sum()


def razao_umidade_2d(R):
    """MR = (M − M_e) / (M0 − M_e)."""
    cfg = R["cfg"]
    return (umidade_media_2d(R) - cfg["Me"]) / (cfg["M0"] - cfg["Me"])


def taxa_evaporacao_total_2d(R):
    """Taxa total de água evaporada na meia-fatia (kg/s) pelas superfícies expostas."""
    cfg = R["cfg"]
    coef = R["coef"]
    w_r, _, area_lat = pesos_volumes_finitos_2d(cfg)

    def fluxo_local(M_s, T_s):
        if cfg["MATERIAL"] == "energia":
            if cfg["ISOTERMA"] == "henderson":
                a_w = atividade_agua_henderson_np(M_s, T_s)
            else:
                lin = cfg["phi_amb"] + (1 - cfg["phi_amb"]) * (M_s - cfg["Me"]) / (cfg["M0"] - cfg["Me"])
                a_w = np.clip(lin, 0, 1)
            return coef["h_m"] * (a_w * rho_saturacao_np(T_s) - R["rho_v_ar"][:, None])
        return densidade_solido(cfg) * coef["h_m"] * (M_s - cfg["Me"])

    # Face superior (y = b_mat)
    J_topo = fluxo_local(R["U"][:, :, -1], R["Tm"][:, :, -1])
    taxa = np.sum(J_topo * w_r[None, :], axis=1)

    # Borda lateral (r = R_mat)
    if cfg["BORDA_LATERAL_EXPOSTA"]:
        J_lat = fluxo_local(R["U"][:, -1, :], R["Tm"][:, -1, :])
        taxa += np.sum(J_lat * area_lat[None, :], axis=1)

    return taxa


def balanco_massa_2d(R):
    """Verifica conservação de massa 2D: (água perdida, água evaporada, erro %)."""
    cfg = R["cfg"]
    rho_s = densidade_solido(cfg)
    w_r, w_y, _ = pesos_volumes_finitos_2d(cfg)
    vol_meia_fatia = np.outer(w_r, w_y).sum()

    M_med = umidade_media_2d(R)
    perdida = rho_s * vol_meia_fatia * (M_med[0] - M_med[-1])
    evaporada = np.trapezoid(taxa_evaporacao_total_2d(R), R["t"])
    erro = abs(perdida - evaporada) / max(abs(evaporada), 1e-12) * 100.0
    return perdida, evaporada, erro


def plotar_campos_2d(R, instante_min):
    """Mapa 2D da umidade M(r, y) e temperatura T_m(r, y) num instante dado (min)."""
    cfg = R["cfg"]
    idx = int(np.argmin(np.abs(tempo_min(R) - instante_min)))
    r_mm = np.linspace(0, cfg["R_mat"] * 1e3, cfg["nr"])
    y_mm = np.linspace(0, cfg["b_mat"] * 1e3, cfg["nb"])
    RR, YY = np.meshgrid(r_mm, y_mm, indexing="ij")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))
    c1 = ax1.contourf(RR, YY, R["U"][idx], levels=20, cmap="YlGnBu")
    fig.colorbar(c1, ax=ax1, label="M (kg/kg b.s.)")
    ax1.set_title(f"Umidade 2D — t = {tempo_min(R)[idx]:.0f} min")
    ax1.set_xlabel("r (mm)")
    ax1.set_ylabel("y (mm)")

    c2 = ax2.contourf(RR, YY, R["Tm"][idx] - 273.15, levels=20, cmap="inferno")
    fig.colorbar(c2, ax=ax2, label="T_m (°C)")
    ax2.set_title(f"Temperatura 2D — t = {tempo_min(R)[idx]:.0f} min")
    ax2.set_xlabel("r (mm)")
    ax2.set_ylabel("y (mm)")

    plt.tight_layout()
    plt.show()


# ==============================================================================
# 7. EXECUÇÃO: VERIFICAÇÃO K&H (2D) E SIMULAÇÃO COM ENTRADAS DA SEÇÃO 5
# ==============================================================================
KH_TABELA3 = np.array([
    [0, 3.874], [20, 3.189], [40, 2.738], [60, 2.088], [75, 1.763],
    [110, 1.246], [145, 0.935], [175, 0.764], [200, 0.720], [225, 0.512],
    [250, 0.453], [275, 0.403], [300, 0.347], [325, 0.323], [350, 0.307],
    [375, 0.292], [400, 0.279], [425, 0.271], [450, 0.247], [475, 0.239],
    [500, 0.241],
])

# 1) Teste de verificação 2D (60 °C, 15 % UR, 0,7 m/s, fatia Ø 33 mm × 4 mm)
R_kh_2d = simular_secagem_2d(
    CFG_SECAGEM,
    AR_MATERIAL_C=60.0,
    RH_AR=0.15,
    V_cam=0.7,
    M0=3.874,
    Me=0.20,
    PROPS_AR="coolprop",
    T_prop=333.15,
    ro_a=1.06,
    tn=9 * 3600 + 500 * 60,
    b_mat=2e-3,
    nr=12,
    nb=7,
)

# 2) Simulação 2D alimentada diretamente pelos resultados da Seção 5
R_sec5_2d = simular_secagem_2d(CFG_SECAGEM, dados_sec5=DADOS_SECAO_5)

print("Verificação K&H 2D:", R_kh_2d["situacao"], "| Erro massa (%):", round(balanco_massa_2d(R_kh_2d)[2], 4))
print("Simulação Seção 5 2D:", R_sec5_2d["situacao"], "| Erro massa (%):", round(balanco_massa_2d(R_sec5_2d)[2], 4))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
ax1.plot(tempo_min(R_kh_2d), umidade_media_2d(R_kh_2d), lw=2, label="Modelo 2D (K&H)")
ax1.plot(KH_TABELA3[:, 0], KH_TABELA3[:, 1], "ko", label="Experimento K&H (Tab. 3)")
ax1.set_xlabel("Tempo (min)")
ax1.set_ylabel("M médio (kg/kg b.s.)")
ax1.set_title("Verificação 2D — 60 °C, 15 % UR, 0,7 m/s")
ax1.grid(True, ls="--", alpha=0.5)
ax1.legend()

ax2.plot(tempo_min(R_sec5_2d), razao_umidade_2d(R_sec5_2d), lw=2, color="tab:green", label="MR médio 2D (Seção 5)")
ax2.set_xlabel("Tempo (min)")
ax2.set_ylabel("Razão de umidade MR (-)")
ax2.set_title("Curva de Secagem 2D — Entradas da Seção 5")
ax2.grid(True, ls="--", alpha=0.5)
ax2.legend()
plt.tight_layout()
plt.show()

plotar_campos_2d(R_sec5_2d, instante_min=300)