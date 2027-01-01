# Modelo de secagem — Testes com distribuições de temperatura de saída do coletor

Notebook derivado de `Modelo_geral_v4.ipynb`, mantendo a infraestrutura física e numérica do secador (Seções 1 e 2) e substituindo os cálculos originais de validação (K&H e Hatami et al.) pelos testes da câmara de secagem sob diferentes perfis temporais de temperatura do ar na saída do coletor solar ($T_{\text{ar,saída}}(t)$ entre 9 h e 19 h).

# 1. Bibliotecas e parâmetros

## 1.1 Bibliotecas
"""

import math

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import CoolProp.CoolProp as CP

from devito import Grid, SpaceDimension, SubDomain
from devito import TimeFunction, Function
from devito import Eq, Operator, solve
from devito import exp, Min, Max

pd.set_option("display.precision", 3)

from pathlib import Path
from devito import configuration

configuration["log-level"] = "WARNING"

"""## 1.2 Parâmetros

Valores do Apêndice A do artigo, salvo quando indicado. As chaves em maiúsculas são **seletores** de modelo.
"""

CFG = dict(
    # --- tempo e malhas ---
    t0=9 * 3600,             # s (9 h)
    tn=19 * 3600,            # s (19 h: cobre o período de todas as figuras do artigo)
    dt=0.04,                 # s (fatia fina: meia-célula da superfície exige dt ≤ ~0,05 s)
    nx=30,                   # pontos ao longo do coletor
    nz=5,                    # pontos na espessura do vidro
    nb=5,                    # pontos na meia-espessura da fatia
    reg_s=60.0,              # intervalo de registro (s)

    # --- radiação (Apêndice A) ---
    lat=32,
    tilt=37,
    dia=200,
    Ic=1357.0,
    B=0.21,
    azimute_sinal=False,

    # --- vidro (Apêndice A) ---
    k_g=5.9,
    C_g=753.0,
    ro_g=2466.0,
    delta_g=4e-3,
    alpha_g=0.1,
    tau_g=0.8,
    eps_g=0.9,               # hipótese

    # --- coletor e ar ---
    L=2.0,
    a=0.1,
    b_col=1.0,
    ro_a=1.09,
    m_dot=0.016,             # kg/s
    T_am=308.15,             # K (35 °C)
    phi_amb=0.40,            # hipótese: umidade relativa do ar ambiente
    PROPS_AR="artigo",
    T_prop=308.15,
    COLETOR="fisico",        # escolha: balanço radiativo placa ↔ vidro ↔ céu
    AR="fisico",
    V_VENTO=4.0,             # escolha: vento (m/s) no Re da Eq. 19
    H_GAM=None,

    # --- placa ---
    alpha_p=0.96,
    eps_p=1.0,
    ro_p=2700.0,
    C_p=900.0,
    l_p=0.02,                # escolha: 2 cm (Apêndice: "2 (m)")

    # --- câmara de secagem ---
    A_cam=0.0375,            # m²: V = 0,4 / 1 / 2 m/s para ṁ = 0,016 / 0,041 / 0,082 kg/s
    V_cam=None,
    L_mat=0.033,             # m: diâmetro da fatia (K&H: 30–36 mm)
    AR_MATERIAL_C=None,      # None = ar que sai do coletor
    RH_AR=None,

    # --- material ---
    MATERIAL="energia",
    b_mat=1.3e-3,            # m: meia-espessura (fatia de 2,6 mm de Hatami et al. 2017, duas faces)
    M0=3.5,
    Me=0.23,
    T0_mat_C=35.0,
    ro_d=960.0,
    ro_w=1000.0,
    PROP="wb",
    INVENTARIO="rho_s0",
    ISOTERMA="henderson",
    D="kh",                  # variante: "hatami_fig9" (com D_TEMP="material")
    D_TEMP="ar",
    D_va=2.6e-5,
    HM="ar",
    F_LAT=0.0,
    REG_TURB=3000.0,
)

"""### Seletores disponíveis

| Seletor | Opções |
|---|---|
| `COLETOR` | `'v2'` (placa troca radiação com o céu e com o vidro) · `'fisico'` (placa só com o vidro, opaco ao infravermelho) |
| `AR` | `'fisico'` (Eq. 13 com h/(ρ_a C_a a)) · `'artigo'` (Eq. 13 literal) |
| `MATERIAL` | `'energia'` (fluxo de vapor, validado) · `'artigo'` (Eqs. 30–31 do artigo) |
| `INVENTARIO` | `'rho_s0'` (correto) · `'rho_d'` (v2) |
| `ISOTERMA` | `'henderson'` · `'linear'` |
| `D` / `D_TEMP` | `'kh'` / `'ar'` (K&H) · `'hatami_fig9'` / `'material'` (Fig. 9 do artigo) · `'eq23'` / `'material'` (Eq. 23 impressa) |
| `PROP` | `'wb'` (Eqs. 26–27 com M em % base úmida) · `'kJ'` (leitura literal) |

## 1.3 Variante de difusividade

D = D_r·exp(−D_e/T). As três leis disponíveis:

| `D` | D_r (m²/s) | D_e (K) | T usada | Origem |
|---|---|---|---|---|
| `'kh'` | 3,41·10⁻⁴ | 4706 | do ar | ajuste à Tabela 4 de K&H (referência deste notebook) |
| `'hatami_fig9'` | 3,94·10⁻⁶ | 2870 | do material | reproduz a Fig. 9 do artigo com a T_m da Fig. 8a (desvio de 0,3 %) |
| `'eq23'` | 1,36·10⁻⁷ | 1610 | do material | Eq. 23 impressa no artigo |
"""

VARIANTE_D = dict(D="hatami_fig9", D_TEMP="material")

"""# 2. Funções do modelo

## 2.1 Radiação solar (Eqs. 1–10)
"""

def radiacao_inclinada(segundos, cfg):
    """Radiação total na superfície inclinada, I_t (W/m²) — Eqs. 1 a 10 do artigo.

    segundos : instantes do dia (s desde 0 h)
    cfg      : dicionário de parâmetros (lat, tilt, dia, Ic, B, azimute_sinal)
    """
    lat = math.radians(cfg["lat"])
    incl = math.radians(cfg["tilt"])
    graus_decl = 23.45 * math.sin(math.radians(360.0 * (284 + cfg["dia"]) / 365.0))
    decl = math.radians(graus_decl)                                  # Eq. 3

    I_t = np.zeros(len(segundos))

    for k, s in enumerate(segundos):
        hora = s / 3600.0
        ang_horario = math.radians((hora - 12.0) * 15.0)

        # altitude solar (Eq. 2)
        sen_beta = (math.cos(lat) * math.cos(ang_horario) * math.cos(decl)
                    + math.sin(lat) * math.sin(decl))
        if sen_beta <= 0:
            continue
        cos_beta = math.sqrt(max(0.0, 1.0 - sen_beta**2))

        # parcelas da radiação (Eqs. 1, 4–7)
        I_DN = cfg["Ic"] * math.exp(-cfg["B"] / sen_beta)
        I_d = 0.135 * I_DN * (1 + math.cos(incl)) / 2
        I_r = (I_DN + I_d) * 0.2 * (1 - math.cos(incl)) / 2

        # azimute solar (Eq. 10)
        if cos_beta < 1e-8:
            sen_phi = 0.0
        else:
            sen_phi = math.cos(decl) * math.sin(ang_horario) / cos_beta
            sen_phi = max(-1.0, min(1.0, sen_phi))

        if cfg["azimute_sinal"] and cos_beta > 1e-8:
            cos_phi = (sen_beta * math.sin(lat) - math.sin(decl)) / (cos_beta * math.cos(lat))
            cos_phi = max(-1.0, min(1.0, cos_phi))
        else:
            cos_phi = math.sqrt(max(0.0, 1.0 - sen_phi**2))

        # ângulo de incidência (Eq. 9) e total (Eq. 8)
        cos_theta = cos_beta * cos_phi * math.sin(incl) + sen_beta * math.cos(incl)
        I_t[k] = I_DN * max(0.0, cos_theta) + I_d + I_r

    return I_t

"""## 2.2 Propriedades do material e isoterma

* **C_m e k_m** (Eqs. 26–27 do artigo = Eqs. 18–19 de K&H): Siebel e Sweat, com M em % base úmida.
* **Isoterma de Henderson**, −ln(1 − a_w) = k·T·M^n, ajustada aos três pares (T, UR, M_e) da Tabela 1 de K&H.
* **Estoque de água**: ρ_s0·M, em coordenada fixa no sólido seco.
"""

R_VAPOR = 461.5          # J/(kg K), constante do vapor d'água

# Isoterma de Henderson ajustada aos três pares (T, UR, M_e) da Tabela 1 de Karim & Hawlader (2005)
HENDERSON_K = 0.5195
HENDERSON_N = 4.321


def rho_saturacao(T):
    """Densidade do vapor saturado (kg/m³) — Magnus. Funciona com números e com símbolos do Devito."""
    Tc = T - 273.15
    return 610.94 * exp(17.625 * Tc / (Tc + 243.04)) / (R_VAPOR * T)


def rho_saturacao_np(T):
    """Mesma função, versão NumPy (para pós-processamento)."""
    Tc = T - 273.15
    return 610.94 * np.exp(17.625 * Tc / (Tc + 243.04)) / (R_VAPOR * T)


def atividade_agua_henderson(M, T):
    """a_w na superfície: −ln(1 − a_w) = k·T·M^n (expressão simbólica do Devito)."""
    M_pos = Max(M, 1e-6)
    return 1 - exp(-HENDERSON_K * T * M_pos**HENDERSON_N)


def atividade_agua_henderson_np(M, T):
    M_pos = np.maximum(M, 1e-6)
    return 1 - np.exp(-HENDERSON_K * T * M_pos**HENDERSON_N)


def umidade_base_umida(M):
    """M em % base úmida (Eqs. 26–27 / K&H Eqs. 18–19 usam M nessa unidade)."""
    return 100.0 * M / (1 + M)


def calor_especifico_material(M, cfg):
    """C_m (J/kg K). 'wb': Siebel (kcal/kg°C, M em % b.u.) — leitura física. 'kJ': leitura literal."""
    if cfg["PROP"] == "wb":
        return 4186.8 * (0.008 * umidade_base_umida(M) + 0.20)
    return 1000.0 * (0.008 * M + 0.20)


def condutividade_material(M, cfg):
    """k_m (W/m K). 'wb': Sweat (M em % b.u.). 'kJ': leitura literal (M base seca)."""
    if cfg["PROP"] == "wb":
        return 0.00493 * umidade_base_umida(M) + 0.148
    return 0.00493 * M + 0.148


def densidade_material(M, cfg):
    """ρ_m(M) (kg/m³) — Eq. 25 (Talla), na forma ρ_d (1 + M)/(1 + f M)."""
    f = cfg["ro_d"] / cfg["ro_w"]
    return cfg["ro_d"] * (1 + M) / (1 + f * M)


def densidade_solido(cfg):
    """Massa de sólido seco por volume de referência (kg/m³), usada no estoque de água ρ_s·M.

    'rho_s0': ρ_m0/(1 + M0) — sólido seco por volume de fruta fresca (correto)
    'rho_d' : ρ_d — densidade intrínseca do sólido seco (erro da v2)
    """
    if cfg["INVENTARIO"] == "rho_d":
        return cfg["ro_d"]
    rho_m0 = densidade_material(cfg["M0"], cfg)
    return rho_m0 / (1 + cfg["M0"])


def difusividade_parametros(cfg):
    """(D_r, D_e) de D = D_r·exp(−D_e/T).

    'eq23': Baini & Langrish, usada pelo artigo (Eq. 23)
    'kh'  : Arrhenius ajustado à Tabela 4 de Karim & Hawlader (0,7 m/s)
    'hatami_fig9': Arrhenius que reproduz a Fig. 9 do artigo com a T_m da Fig. 8a
    """
    if cfg["D"] == "kh":
        return 3.41e-4, 4706.0
    if cfg["D"] == "hatami_fig9":
        return 3.94e-6, 2870.0
    return 1.36e-7, 1610.0


def entalpia_vaporizacao():
    h_v = CP.PropsSI("H", "T", 323.15, "Q", 1, "Water")
    h_l = CP.PropsSI("H", "T", 323.15, "Q", 0, "Water")
    return h_v - h_l

"""## 2.3 Coeficientes de transferência

* Duto do coletor: Eq. 14. Vidro–ambiente: Eq. 19.
* Câmara: h da Eq. 33 com o diâmetro da fatia; h_m por Chilton-Colburn (Sh = Nu·(Sc/Pr)^⅓).
"""

def propriedades_ar(cfg):
    """(μ, k_a, c_a) do ar. 'artigo': k_a e C_a do Apêndice A; 'coolprop': CoolProp em T_prop."""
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
    """Eq. 32-a (laminar) ou 32-b (turbulento)."""
    if Re < cfg["REG_TURB"]:
        return 0.332 * Re**0.5 * Sc**0.33
    return 0.0296 * Re**0.8 * Sc**(1 / 3)


def coeficientes(cfg):
    """Coeficientes de transferência do coletor e da câmara de secagem."""
    mu, k_a, c_a = propriedades_ar(cfg)
    ro_a = cfg["ro_a"]

    # --- duto do coletor (Eq. 14) ---
    u = cfg["m_dot"] / (ro_a * cfg["a"] * cfg["b_col"])
    Re = ro_a * u * cfg["L"] / mu
    Pr = c_a * mu / k_a
    graetz = Re * Pr * cfg["a"] / cfg["L"]

    if graetz > 70:
        Nu = 7.6
    else:
        Nu = 1.85 * graetz**(1 / 3)

    h_ga = Nu * k_a / cfg["a"]

    # --- vidro-ambiente (Eq. 19) ---
    if cfg["H_GAM"] is not None:
        h_gam = cfg["H_GAM"]
    else:
        if cfg["V_VENTO"] is None:
            Re_ext = Re
        else:
            Re_ext = ro_a * cfg["V_VENTO"] * cfg["L"] / mu
        h_gam = 0.86 * Re_ext**0.5 * Pr**(1 / 3) * k_a / cfg["L"]

    # --- câmara de secagem ---
    if cfg["V_cam"] is not None:
        V = cfg["V_cam"]
    else:
        V = cfg["m_dot"] / (ro_a * cfg["A_cam"])

    L_m = cfg["L_mat"]
    Re_m = ro_a * V * L_m / mu
    Nu_m = 0.37 * Re_m**0.6                                           # Eq. 33
    h_ma = Nu_m * k_a / L_m

    D_r, D_e = difusividade_parametros(cfg)
    D0 = D_r * math.exp(-D_e / 308.15)

    if cfg["MATERIAL"] == "energia":
        # coeficiente de massa do lado do ar, pela analogia de Chilton-Colburn com a Eq. 33
        Sc = mu / ro_a / cfg["D_va"]
        Sh = Nu_m * (Sc / Pr)**(1 / 3)
        h_m = Sh * cfg["D_va"] / L_m
    else:
        # Eq. 32 literal; D0 da Eq. 32 = difusividade vapor-ar ('ar') ou do sólido ('material')
        if cfg["HM"] == "ar":
            D_ref = cfg["D_va"]
        else:
            D_ref = D0
        Sc = mu / ro_a / D_ref
        Sh = sherwood_eq32(Re_m, Sc, cfg)
        h_m = Sh * D_ref / L_m

    return dict(mu=mu, k_a=k_a, c_a=c_a, u=u, Re=Re, Pr=Pr, h_ga=h_ga, h_pa=h_ga, h_gam=h_gam,
                V=V, Re_m=Re_m, h_ma=h_ma, Sh=Sh, h_m=h_m, D0=D0,
                Bi_m=h_m * cfg["b_mat"] / D0, h_fg=entalpia_vaporizacao())

"""## 2.4 Estabilidade do esquema explícito

Os números de Fourier, CFL e das meias-células são calculados no pior caso antes de cada simulação; se algum passar do limite, a simulação não começa.
"""

def umidade_vapor_ar(cfg):
    """Concentração de vapor no ar de secagem, ρ_v∞ (kg/m³)."""
    if cfg["AR_MATERIAL_C"] is not None:
        return cfg["RH_AR"] * rho_saturacao_np(cfg["AR_MATERIAL_C"] + 273.15)
    # ar ambiente aquecido no coletor: umidade absoluta constante
    return cfg["phi_amb"] * rho_saturacao_np(cfg["T_am"])


def verificar_estabilidade(cfg, coef):
    """Números de estabilidade do esquema explícito (pior caso). Levanta erro se algum limite for violado."""
    dt = cfg["dt"]
    dz = cfg["delta_g"] / (cfg["nz"] - 1)
    dx = cfg["L"] / (cfg["nx"] - 1)
    dy = cfg["b_mat"] / (cfg["nb"] - 1)

    M_faixa = np.linspace(0.15, cfg["M0"], 200)
    D_r, D_e = difusividade_parametros(cfg)
    D_max = D_r * math.exp(-D_e / 345.0)

    numeros = {}
    numeros["Fo vidro (< 0,5)"] = cfg["k_g"] / (cfg["ro_g"] * cfg["C_g"]) * dt / dz**2
    numeros["CFL ar (< 1)"] = coef["u"] * dt / dx
    numeros["Fo umidade (< 0,5)"] = D_max * dt / dy**2

    k_m = condutividade_material(M_faixa, cfg)

    if cfg["MATERIAL"] == "energia":
        rho_s = densidade_solido(cfg)
        C_vol = rho_s * (1 + M_faixa) * calor_especifico_material(M_faixa, cfg)
        Fo_T = np.max(k_m / C_vol) * dt / dy**2

        # derivadas do fluxo de vapor, avaliadas a 345 K (acima da maior T do ar) para cada M da faixa
        T_q = 345.0
        drho_dT = rho_saturacao_np(T_q + 0.5) - rho_saturacao_np(T_q - 0.5)
        if cfg["ISOTERMA"] == "henderson":
            aw = atividade_agua_henderson_np(M_faixa, T_q)
        else:
            aw = np.clip(cfg["phi_amb"] + (1 - cfg["phi_amb"]) * (M_faixa - cfg["Me"]) / (cfg["M0"] - cfg["Me"]), 0, 1)
        daw_dM = np.abs(np.gradient(aw, M_faixa))

        dJ_dM = coef["h_m"] * rho_saturacao_np(T_q) * daw_dM
        dJ_dT = coef["h_m"] * aw * drho_dT

        Fo_T_M = k_m / C_vol * dt / dy**2
        perdas_T = coef["h_ma"] + coef["h_fg"] * dJ_dT

        numeros["Fo temperatura (< 0,5)"] = Fo_T
        numeros["meia-célula T (< 1)"] = np.max(2 * Fo_T_M + 2 * dt * perdas_T / (C_vol * dy))
        numeros["meia-célula M (< 1)"] = 2 * numeros["Fo umidade (< 0,5)"] + 2 * dt * np.max(dJ_dM) / (rho_s * dy)
    else:
        C_vol = densidade_material(M_faixa, cfg) * calor_especifico_material(M_faixa, cfg)
        Fo_T = np.max(k_m / C_vol) * dt / dy**2
        numeros["Fo temperatura (< 0,5)"] = Fo_T
        numeros["meia-célula T (< 1; Robin implícito)"] = 2 * Fo_T

    violados = {}
    for nome, valor in numeros.items():
        limite = 1.0 if "< 1" in nome else 0.5
        if valor >= limite:
            violados[nome] = round(float(valor), 3)

    if violados:
        raise ValueError(f"Esquema instável: {violados}. Reduza dt ou use menos pontos (nb).")

    return numeros

"""## 2.5 Simulador

1. **Malhas e campos**: vidro (x, z), ar e placa (x), material (y). Os nós de contorno do material ficam em subdomínios próprios (`Base`, `Superficie`).
2. **Coletor**: vidro, placa e ar.
3. **Material**: umidade e temperatura da fatia.
4. **Integração no tempo**: avança e registra os campos a cada minuto.

O coletor e o material têm grades diferentes, e cada grade tem o **seu** índice de passo (`t` no coletor, `time_s` no material). Cada equação usa o índice das funções que ela escreve; misturar os dois faz o Devito separar as equações em laços de tempo independentes (o erro da v3).

### Malhas e campos
"""

class Interior(SubDomain):
    """Pontos internos do vidro (exclui as faces z = 0 e z = δ)."""
    name = "interior"

    def define(self, dimensions):
        x, z = dimensions
        return {x: x, z: ("middle", 1, 1)}


class Interno(SubDomain):
    """Pontos internos do material (exclui y = 0 e a superfície)."""
    name = "interno"

    def define(self, dimensions):
        y, = dimensions
        return {y: ("middle", 1, 1)}


class Base(SubDomain):
    """Nó y = 0 do material (bandeja ou plano de simetria)."""
    name = "base"

    def define(self, dimensions):
        y, = dimensions
        return {y: ("left", 1)}


class Superficie(SubDomain):
    """Nó da superfície exposta do material (y = b)."""
    name = "superficie"

    def define(self, dimensions):
        y, = dimensions
        return {y: ("right", 1)}


def criar_malhas_e_campos(cfg):
    """Malhas do coletor (x, z) e do material (y), e os campos de temperatura e umidade."""
    x = SpaceDimension("x")
    z = SpaceDimension("z")
    y = SpaceDimension("y")

    grid = Grid(shape=(cfg["nx"], cfg["nz"]), extent=(cfg["L"], cfg["delta_g"]),
                dimensions=(x, z), dtype=np.float64)
    grid_mat = Grid(shape=(cfg["nb"],), extent=(cfg["b_mat"],), dimensions=(y,),
                    dtype=np.float64, time_dimension=grid.time_dim)

    t = grid.stepping_dim            # índice de passo: usar SEMPRE este nas funções com buffer
    nx = cfg["nx"]

    campos = dict(
        Tg=TimeFunction(name="T_g", grid=grid, space_order=2),                                     # vidro (x, z)
        Ta=TimeFunction(name="T_a", grid=grid, dimensions=(t, x), shape=(2, nx), space_order=1),   # ar (x)
        Tp=TimeFunction(name="T_p", grid=grid, dimensions=(t, x), shape=(2, nx), space_order=1),   # placa (x)
        U=TimeFunction(name="U", grid=grid_mat, space_order=2),                                    # umidade (y)
        Tm=TimeFunction(name="T_m", grid=grid_mat, space_order=2),                                 # T do material (y)
    )

    for nome in ("Tg", "Ta", "Tp"):
        campos[nome].data_with_halo[:] = cfg["T_am"]
    campos["Tm"].data_with_halo[:] = cfg["T0_mat_C"] + 273.15
    campos["U"].data_with_halo[:] = cfg["M0"]

    malha = dict(grid=grid, grid_mat=grid_mat, t=t, time=grid.time_dim,
                 interior=Interior(grid=grid), interno=Interno(grid=grid_mat),
                 base=Base(grid=grid_mat), superficie=Superficie(grid=grid_mat))
    return malha, campos

"""### Coletor (Eqs. 11–13)"""

def equacoes_coletor(cfg, coef, malha, campos, I_t):
    """Vidro (Eq. 11), placa (Eq. 12) e ar (Eq. 13), com as condições de contorno conforme cfg['COLETOR']."""
    Tg = campos["Tg"]
    Ta = campos["Ta"]
    Tp = campos["Tp"]
    t = malha["t"]
    x = malha["grid"].dimensions[0]
    dz = malha["grid"].spacing[1]
    nz = cfg["nz"]

    sigma = 5.67e-8
    T_am = cfg["T_am"]
    T_ceu = 0.0552 * T_am**1.5                                          # Swinbank (Eq. 15)
    k_g = cfg["k_g"]

    Tg_int = Tg[t, x, 0]
    Tg_ext = Tg[t, x, nz - 1]

    # --- vidro: interior ---
    difus_vidro = k_g / (cfg["ro_g"] * cfg["C_g"])
    fonte_vidro = I_t * cfg["alpha_g"] / (cfg["ro_g"] * cfg["C_g"] * cfg["delta_g"])
    eq_vidro = Eq(Tg.forward, solve(Eq(Tg.dt, difus_vidro * Tg.dz2 + fonte_vidro), Tg.forward),
                  subdomain=malha["interior"])

    # --- radiação placa ↔ vidro ---
    fator_pg = 1 / cfg["eps_p"] + 1 / cfg["eps_g"] - 1
    h_rpg = sigma * (Tp[t, x]**2 + Tg_int**2) * (Tp[t, x] + Tg_int) / fator_pg

    # --- vidro: faces ---
    modo = cfg["COLETOR"]

    if modo in ("v2", "fisico"):
        h_rceu = cfg["eps_g"] * sigma * (Tg_ext**2 + T_ceu**2) * (Tg_ext + T_ceu)
        num_int = k_g * Tg[t, x, 1] + dz * (coef["h_ga"] * Ta[t, x] + h_rpg * Tp[t, x])
        den_int = k_g + dz * (coef["h_ga"] + h_rpg)
        num_ext = k_g * Tg[t, x, nz - 2] + dz * (coef["h_gam"] * T_am + h_rceu * T_ceu)
        den_ext = k_g + dz * (coef["h_gam"] + h_rceu)
        eq_face_int = Eq(Tg[t + 1, x, 0], num_int / den_int)
        eq_face_ext = Eq(Tg[t + 1, x, nz - 1], num_ext / den_ext)

    elif modo == "artigo":
        num_int = k_g * Tg[t, x, 1] + coef["h_ga"] * dz * Ta[t, x]
        num_ext = k_g * Tg[t, x, nz - 2] + coef["h_gam"] * dz * T_am
        eq_face_int = Eq(Tg[t + 1, x, 0], num_int / (k_g + coef["h_ga"] * dz))
        eq_face_ext = Eq(Tg[t + 1, x, nz - 1], num_ext / (k_g + coef["h_gam"] * dz))

    elif modo == "fig4":
        eq_face_int = Eq(Tg[t + 1, x, 0], Ta[t, x])
        eq_face_ext = Eq(Tg[t + 1, x, nz - 1], T_am)

    else:
        raise ValueError("COLETOR deve ser 'v2', 'fisico', 'artigo' ou 'fig4'")

    # --- placa (Eq. 12) ---
    rcl = cfg["ro_p"] * cfg["C_p"] * cfg["l_p"]
    h_rpceu = sigma * (Tp**2 + T_ceu**2) * (Tp + T_ceu) / fator_pg       # Eq. 15 (com ε_g; o artigo traz τ_g)

    if modo == "fisico":
        fator_ceu = 0.0          # vidro opaco ao infravermelho: a placa troca radiação só com o vidro
    else:
        fator_ceu = 1.0          # como a Eq. 12 do artigo: placa → céu e placa → vidro

    ganho_solar = I_t * cfg["tau_g"] * cfg["alpha_p"] / rcl
    eq12 = Eq(Tp.dt,
              ganho_solar
              + coef["h_pa"] / rcl * (Ta - Tp)
              - fator_ceu * h_rpceu / rcl * (Tp - T_ceu)
              - h_rpg / rcl * (Tp - Tg_int))
    eq_placa = Eq(Tp.forward, solve(eq12, Tp.forward))

    # --- ar no duto (Eq. 13) ---
    if cfg["AR"] == "fisico":
        c_ar = 1.0 / (cfg["ro_a"] * coef["c_a"] * cfg["a"])
    else:
        c_ar = cfg["b_col"] / (cfg["ro_a"] * coef["c_a"] * cfg["L"] * cfg["b_col"])

    eq13 = Eq(Ta.dt,
              -coef["u"] * Ta.dxl
              + c_ar * coef["h_ga"] * (Tg_int - Ta)
              + c_ar * coef["h_pa"] * (Tp - Ta))
    eq_ar = Eq(Ta.forward, solve(eq13, Ta.forward))
    eq_entrada = Eq(Ta[t + 1, 0], T_am)

    return [eq_placa, eq_ar, eq_entrada, eq_face_int, eq_vidro, eq_face_ext]

"""### Material

Forma conservativa: em cada face entre dois nós, o fluxo usa D e k médios dos dois nós.

* Interior: ρ_s·dy·dM/dt = F_dir − F_esq, com F = D_face·ΔM/dy (e o análogo para T com k_face)
* Superfície (modo `'energia'`), com J = h_m·(a_w·ρ_sat(T_s) − ρ_v∞):
  * água: ρ_s·(dy/2)·dM_s/dt = ρ_s·D_face·(M_{N−1} − M_s)/dy − J
  * energia: C·(dy/2)·dT_s/dt = k_face·(T_{N−1} − T_s)/dy + h·(T_ar − T_s) − J·h_fg
"""

def equacoes_material(cfg, coef, malha, campos, T_ar, q_extra=0):
    """Material: Eqs. 20–21 no interior e meias-células nos contornos.

    MATERIAL = 'energia': superfície com fluxo de vapor J = h_m (a_w ρ_sat(T_s) − ρ_v∞),
                          o mesmo J nos balanços de água e de energia (validado contra K&H).
    MATERIAL = 'artigo' : Eqs. 30–31 do artigo (Robin em M), termo latente multiplicado por F_LAT.
    q_extra  : calor adicional absorvido na superfície exposta (W/m² de face), ex.: radiação solar na câmara.
    """
    U = campos["U"]
    Tm = campos["Tm"]
    # passo de tempo das funções do material: é a dimensão de U e T_m (time_s), que NÃO é
    # o mesmo objeto do passo do coletor (t). Misturar os dois faz o Devito separar os
    # contornos do material num segundo laço de tempo, desacoplado do interior.
    t = U.dimensions[0]
    dts = malha["time"].spacing
    dy = malha["grid_mat"].spacing[0]
    nb = cfg["nb"]
    h_fg = coef["h_fg"]
    h_ma = coef["h_ma"]
    h_m = coef["h_m"]

    D_r, D_e = difusividade_parametros(cfg)

    def difusividade(T_m_local):
        if cfg["D_TEMP"] == "ar":
            return D_r * exp(-D_e / T_ar)          # K&H: D_ref indexado pela temperatura do ar
        return D_r * exp(-D_e / T_m_local)        # Eq. 22: temperatura do material

    def k_m(M):
        return condutividade_material(M, cfg)

    if cfg["MATERIAL"] == "energia":
        rho_s = densidade_solido(cfg)

        def capacidade(M):
            return rho_s * (1 + M) * calor_especifico_material(M, cfg)
    else:
        def capacidade(M):
            return densidade_material(M, cfg) * calor_especifico_material(M, cfg)

    # --- interior: forma conservativa, com D e k médios em cada face entre dois nós ---
    #     Os nós de contorno são escritos em subdomínios (índice y relativo), e não com
    #     índices fixos; todos usam o passo t do material, no mesmo laço de tempo do interior.
    y = malha["grid_mat"].dimensions[0]
    na_base = malha["base"]
    na_superficie = malha["superficie"]

    def D_face(lado):
        """D na face entre o nó y e o vizinho y + lado (lado = +1 ou −1)."""
        return 0.5 * (difusividade(Tm[t, y]) + difusividade(Tm[t, y + lado]))

    def k_face(lado):
        """k_m na face entre o nó y e o vizinho y + lado."""
        return 0.5 * (k_m(U[t, y]) + k_m(U[t, y + lado]))

    fluxo_U_dir = D_face(1) * (U[t, y + 1] - U[t, y]) / dy
    fluxo_U_esq = D_face(-1) * (U[t, y] - U[t, y - 1]) / dy
    fluxo_T_dir = k_face(1) * (Tm[t, y + 1] - Tm[t, y]) / dy
    fluxo_T_esq = k_face(-1) * (Tm[t, y] - Tm[t, y - 1]) / dy

    eq_U = Eq(U[t + 1, y], U[t, y] + dts / dy * (fluxo_U_dir - fluxo_U_esq),
              subdomain=malha["interno"])
    eq_T = Eq(Tm[t + 1, y], Tm[t, y] + dts / (capacidade(U[t, y]) * dy) * (fluxo_T_dir - fluxo_T_esq),
              subdomain=malha["interno"])

    # --- y = 0: plano de simetria (duas faces expostas) ou bandeja (uma face) — fluxo nulo ---
    M0_ = U[t, y]
    T0_ = Tm[t, y]
    eq_U0 = Eq(U[t + 1, y], M0_ + dts * (2 / dy) * fluxo_U_dir, subdomain=na_base)
    eq_T0 = Eq(Tm[t + 1, y], T0_ + dts * 2 / (capacidade(M0_) * dy) * fluxo_T_dir, subdomain=na_base)

    # --- superfície exposta ---
    M_s = U[t, y]
    T_s = Tm[t, y]
    fluxo_difusivo = -fluxo_U_esq
    conducao = -fluxo_T_esq

    if callable(q_extra):
        q_extra = q_extra(T_s)                 # calor que depende da temperatura da superfície

    if cfg["MATERIAL"] == "energia":
        if cfg["ISOTERMA"] == "henderson":
            a_w = atividade_agua_henderson(M_s, T_s)
        else:
            linear = cfg["phi_amb"] + (1 - cfg["phi_amb"]) * (M_s - cfg["Me"]) / (cfg["M0"] - cfg["Me"])
            a_w = Min(1.0, Max(0.0, linear))

        J = h_m * (a_w * rho_saturacao(T_s) - umidade_vapor_ar(cfg))         # kg/(m² s)

        eq_Us = Eq(U[t + 1, y], M_s + dts * (2 / dy) * (fluxo_difusivo - J / rho_s),
                   subdomain=na_superficie)
        balanco_T = conducao + h_ma * (T_ar - T_s) - J * h_fg + q_extra
        eq_Ts = Eq(Tm[t + 1, y], T_s + dts * 2 / (capacidade(M_s) * dy) * balanco_T,
                   subdomain=na_superficie)

    else:
        # Eq. 30 com o termo de Robin implícito (estável com Bi_m >> 1)
        M_novo = (M_s + dts * (2 / dy) * (fluxo_difusivo + h_m * cfg["Me"])) / (1 + dts * 2 * h_m / dy)
        eq_Us = Eq(U[t + 1, y], M_novo, subdomain=na_superficie)

        # Eq. 31: ρ = sólido seco por volume (E10), termo latente × F_LAT
        q_latente = cfg["F_LAT"] * densidade_solido(cfg) * h_m * (M_novo - cfg["Me"]) * h_fg
        beta = dts * 2 / (capacidade(M_s) * dy)
        numerador = T_s + beta * (conducao + h_ma * T_ar - q_latente + q_extra)
        eq_Ts = Eq(Tm[t + 1, y], numerador / (1 + beta * h_ma), subdomain=na_superficie)

    return [eq_U, eq_T, eq_U0, eq_T0, eq_Us, eq_Ts]

"""### Integração no tempo"""

def integrar(op, campos, cfg, I_serie):
    """Avança no tempo e registra os campos a cada reg_s segundos."""
    dt = cfg["dt"]
    nt = int(round((cfg["tn"] - cfg["t0"]) / dt))
    passo = int(round(cfg["reg_s"] / dt))
    nreg = nt // passo + 1

    R = dict(t=np.zeros(nreg), Tg=np.zeros((nreg, cfg["nz"])), Ta=np.zeros((nreg, 2)),
             Tp=np.zeros(nreg), U=np.zeros((nreg, cfg["nb"])), Tm=np.zeros((nreg, cfg["nb"])),
             I=I_serie[::passo][:nreg])

    def registrar(n, k):
        s = n % 2                    # buffer de 2 níveis no tempo
        R["t"][k] = cfg["t0"] + n * dt
        R["Tg"][k] = campos["Tg"].data[s, -1, :]
        R["Ta"][k] = campos["Ta"].data[s, [0, -1]]
        R["Tp"][k] = campos["Tp"].data[s, -1]
        R["U"][k] = campos["U"].data[s]
        R["Tm"][k] = campos["Tm"].data[s]

    registrar(0, 0)
    n = 0

    for k in range(1, nreg):
        n_novo = min(k * passo, nt)
        op.apply(time_m=n, time_M=n_novo - 1, dt=dt)
        n = n_novo
        registrar(n, k)

        finito = np.isfinite(R["U"][k]).all() and np.isfinite(R["Tm"][k]).all()
        umidade_fisica = finito and R["U"][k].min() >= 0

        if not finito:
            R["situacao"] = f"divergiu (NaN) às {R['t'][k] / 3600:.2f} h"
        elif not umidade_fisica:
            R["situacao"] = f"interrompida: M < 0 às {R['t'][k] / 3600:.2f} h"

        if not umidade_fisica:
            for chave in ("t", "Tg", "Ta", "Tp", "U", "Tm", "I"):
                R[chave] = R[chave][:k + 1]
            break

    if "situacao" not in R:
        R["situacao"] = "ok"

    return R


def simular(cfg_base, **alteracoes):
    """Roda o secador completo. Ex.: simular(CFG) ou simular(CFG, m_dot=0.041)."""
    cfg = dict(cfg_base)
    cfg.update(alteracoes)

    coef = coeficientes(cfg)
    estab = verificar_estabilidade(cfg, coef)

    malha, campos = criar_malhas_e_campos(cfg)

    nt = int(round((cfg["tn"] - cfg["t0"]) / cfg["dt"]))
    segundos = np.linspace(cfg["t0"], cfg["tn"], nt + 1)
    I_serie = radiacao_inclinada(segundos, cfg)
    I_t = Function(name="I_t", dimensions=(malha["time"],), shape=(nt + 1,), dtype=np.float64)
    I_t.data[:] = I_serie

    if cfg.get("T_AR_SERIE") is not None:
        horas_ar, T_ar_C = cfg["T_AR_SERIE"]                         # ar imposto como série (h, °C)
        T_ar_material = Function(name="T_ar_imp", dimensions=(malha["time"],), shape=(nt + 1,), dtype=np.float64)
        T_ar_material.data[:] = np.interp(segundos / 3600, horas_ar, T_ar_C) + 273.15
    elif cfg["AR_MATERIAL_C"] is None:
        T_ar_material = campos["Ta"][malha["t"], cfg["nx"] - 1]     # ar que sai do coletor
    else:
        T_ar_material = cfg["AR_MATERIAL_C"] + 273.15                 # ar imposto (verificação)

    F_INJ = cfg.get("F_INJ", 0.0)
    if cfg.get("T_M_ALVO") is not None:
        # inversão: calor injetado que faz a superfície acompanhar uma temperatura medida (h, °C);
        # q = máx(0, K·(T_alvo − T_s)), com ganho K alto (W/m²K)
        horas_alvo, T_alvo_C = cfg["T_M_ALVO"]
        T_alvo = Function(name="T_alvo", dimensions=(malha["time"],), shape=(nt + 1,), dtype=np.float64)
        T_alvo.data[:] = np.interp(segundos / 3600, horas_alvo, T_alvo_C) + 273.15
        ganho = cfg["K_INV"]

        def q_injetado(T_s):
            return Max(0.0, ganho * (T_alvo - T_s))
    elif F_INJ:
        q_injetado = F_INJ * I_t                                      # radiação solar absorvida pela fatia
    else:
        q_injetado = 0

    eqs = equacoes_coletor(cfg, coef, malha, campos, I_t)
    eqs += equacoes_material(cfg, coef, malha, campos, T_ar_material, q_injetado)
    op = Operator(eqs)

    R = integrar(op, campos, cfg, I_serie)
    R["cfg"] = cfg
    R["coef"] = coef
    R["estab"] = estab
    return R

"""## 2.6 Pós-processamento"""

def tempo_min(R):
    """Tempo de secagem (min) desde o início da simulação."""
    return (R["t"] - R["t"][0]) / 60


def hora(R):
    return R["t"] / 3600


def umidade_media(R):
    """Umidade média da fatia (regra do trapézio)."""
    b = R["cfg"]["b_mat"]
    y = np.linspace(0, b, R["U"].shape[1])
    return np.trapezoid(R["U"], y, axis=1) / b


def razao_umidade(R):
    """MR = (M − M_e)/(M0 − M_e) — Eq. 34."""
    cfg = R["cfg"]
    return (umidade_media(R) - cfg["Me"]) / (cfg["M0"] - cfg["Me"])


def fluxo_vapor(R):
    """Fluxo de água na superfície (kg/m² s), com a mesma expressão da condição de contorno."""
    cfg = R["cfg"]
    coef = R["coef"]
    M_s = R["U"][:, -1]
    T_s = R["Tm"][:, -1]

    if cfg["MATERIAL"] == "energia":
        if cfg["ISOTERMA"] == "henderson":
            a_w = atividade_agua_henderson_np(M_s, T_s)
        else:
            linear = cfg["phi_amb"] + (1 - cfg["phi_amb"]) * (M_s - cfg["Me"]) / (cfg["M0"] - cfg["Me"])
            a_w = np.clip(linear, 0, 1)
        return coef["h_m"] * (a_w * rho_saturacao_np(T_s) - umidade_vapor_ar(cfg))

    return densidade_solido(cfg) * coef["h_m"] * (M_s - cfg["Me"])


def balanco_massa(R):
    """(água perdida pelo perfil de M, água pelo ∫J dt, erro %) em kg/m² de face."""
    cfg = R["cfg"]
    rho_s = densidade_solido(cfg)
    M_med = umidade_media(R)
    perdida = rho_s * cfg["b_mat"] * (M_med[0] - M_med[-1])
    evaporada = np.trapezoid(fluxo_vapor(R), R["t"])
    erro = abs(perdida - evaporada) / max(abs(evaporada), 1e-12) * 100
    return perdida, evaporada, erro

def tempo_ate(R, mr_alvo):
    """Primeiro instante (min) em que MR fica abaixo de mr_alvo; NaN se não chegar."""
    mr = razao_umidade(R)
    abaixo = np.where(mr <= mr_alvo)[0]
    if len(abaixo) == 0:
        return np.nan
    return tempo_min(R)[abaixo[0]]


def valor_as(R, hora_alvo, serie):
    """Valor de uma série registrada numa hora do dia."""
    return np.interp(hora_alvo * 3600, R["t"], serie)


def difusividade_registrada(R):
    """D (m²/s) ao longo do tempo, com a mesma lei e a mesma temperatura usadas na simulação."""
    cfg = R["cfg"]
    D_r, D_e = difusividade_parametros(cfg)
    if cfg["D_TEMP"] == "ar":
        T = R["Ta"][:, 1]
    else:
        T = R["Tm"].mean(axis=1)
    return D_r * np.exp(-D_e / T)

"""# 3. Testes de secagem com distribuições de temperatura de saída do coletor

Injeção de séries temporais $T_{\text{ar,saída}}(t)$ (9 h às 19 h, $T_{\text{amb}} = 35\,^\circ\text{C}$) diretamente na entrada da câmara de secagem via `T_AR_SERIE=(horas, T_ar_C)`:

1. **Solar pico alto ($63{,}0\,^\circ\text{C}$, $\dot{m} = 0{,}016\text{ kg/s}$):** rampa matinal suave seguida de perfil gaussiano com pico às 13h15.
2. **Solar com nuvens ($\dot{m} = 0{,}016\text{ kg/s}$):** envelope solar com quedas transitórias de $-9\,^\circ\text{C}$ (11h30) e $-11\,^\circ\text{C}$ (14h30).
3. **Platô controlado / armazenamento térmico ($58{,}0\,^\circ\text{C}$, $\dot{m} = 0{,}016\text{ kg/s}$):** aquecimento exponencial até $58{,}0\,^\circ\text{C}$ com estabilização durante a janela útil.
4. **Solar vazão média ($48{,}5\,^\circ\text{C}$, $\dot{m} = 0{,}041\text{ kg/s}$):** maior velocidade na câmara ($V \approx 1{,}0\text{ m/s}$) com menor elevação térmica.
5. **Coletor físico acoplado (referência):** simulação completa acoplada coletor + câmara com $\dot{m} = 0{,}016\text{ kg/s}$.

## 3.1 Geração das distribuições de temperatura de saída do coletor
"""

# === CÉLULA 1: Geração das distribuições de temperatura de saída do coletor ===
horas_dist = np.linspace(CFG["t0"] / 3600, CFG["tn"] / 3600, 601)  # passo de 1 min
T_amb_C = CFG["T_am"] - 273.15  # 35,0 °C
rampa_matinal = np.clip((horas_dist - 9.0) / 0.8, 0.0, 1.0)

# 1. Perfil solar típico (baixa vazão, pico 63 °C às 13h15)
T_solar_pico = T_amb_C + rampa_matinal * (63.0 - T_amb_C) * np.exp(
    -0.5 * ((horas_dist - 13.25) / 2.2) ** 2
)

# 2. Perfil solar com sombreamento/nuvens
pert_nuvens = -9.0 * np.exp(
    -0.5 * ((horas_dist - 11.5) / 0.25) ** 2
) - 11.0 * np.exp(-0.5 * ((horas_dist - 14.5) / 0.35) ** 2)
T_solar_nuvens = np.maximum(T_amb_C, T_solar_pico + pert_nuvens)

# 3. Perfil com platô controlado / armazenamento térmico (58 °C)
T_plato_58 = T_amb_C + (58.0 - T_amb_C) * (
    1.0 - np.exp(-(horas_dist - 9.0) / 0.7)
) * np.clip((19.5 - horas_dist) / 1.5, 0.3, 1.0)

# 4. Perfil solar em vazão média (pico 48,5 °C às 13h30)
T_solar_vmedia = T_amb_C + rampa_matinal * (48.5 - T_amb_C) * np.exp(
    -0.5 * ((horas_dist - 13.5) / 2.4) ** 2
)

CENARIOS_AR = {
    "1. Solar pico alto (63 °C)": dict(
        T_AR_SERIE=(horas_dist, T_solar_pico), m_dot=0.016
    ),
    "2. Solar com nuvens": dict(
        T_AR_SERIE=(horas_dist, T_solar_nuvens), m_dot=0.016
    ),
    "3. Platô controlado (58 °C)": dict(
        T_AR_SERIE=(horas_dist, T_plato_58), m_dot=0.016
    ),
    "4. Solar vazão média (48,5 °C)": dict(
        T_AR_SERIE=(horas_dist, T_solar_vmedia), m_dot=0.041
    ),
    "5. Coletor físico acoplado (ref.)": dict(
        T_AR_SERIE=None, AR_MATERIAL_C=None, m_dot=0.016
    ),
}

"""## 3.2 Execução dos testes de secagem e tabela comparativa

"""

# === CÉLULA 2: Execução dos testes de secagem e tabela comparativa ===
resultados_teste = {}
resultados_teste_var = {}
tabela_testes = []

for nome, params in CENARIOS_AR.items():
    R_base = simular(CFG, **params)
    R_var = simular(CFG, **params, **VARIANTE_D)
    resultados_teste[nome] = R_base
    resultados_teste_var[nome] = R_var

    # Série de T_ar que entrou na câmara (°C)
    if params.get("T_AR_SERIE") is not None:
        h_s, t_s = params["T_AR_SERIE"]
        Ta_in_C = np.interp(hora(R_base), h_s, t_s)
    else:
        Ta_in_C = R_base["Ta"][:, 1] - 273.15

    M_med = umidade_media(R_base)
    MR = razao_umidade(R_base)
    J_serie = fluxo_vapor(R_base)
    _, _, erro_m = balanco_massa(R_base)

    tabela_testes.append({
        "Cenário": nome,
        "Situação": R_base["situacao"],
        "T_ar máx (°C)": round(float(Ta_in_C.max()), 1),
        "T_ar média (°C)": round(float(Ta_in_C.mean()), 1),
        "t (MR ≤ 0,10) [kh] (min)": round(float(tempo_ate(R_base, 0.10)), 1),
        "t (MR ≤ 0,10) [fig9] (min)": round(float(tempo_ate(R_var, 0.10)), 1),
        "M final (kg/kg b.s.)": round(float(M_med[-1]), 3),
        "MR final": round(float(MR[-1]), 3),
        "T_s máx alimento (°C)": round(
            float(R_base["Tm"][:, -1].max() - 273.15), 1
        ),
        "J máx (g/m²·s)": round(float(J_serie.max() * 1000), 3),
        "Erro massa (%)": round(float(erro_m), 3),
    })

df_testes = pd.DataFrame(tabela_testes)
display(df_testes)

"""## 3.3 Visualização diagnóstica dos testes

"""

# === CÉLULA 3: Visualização diagnóstica dos testes ===
fig, axs = plt.subplots(2, 2, figsize=(15, 10))
cores = [
    "tab:red",
    "tab:blue",
    "tab:green",
    "tab:orange",
    "k",
]

for (nome, R_b), cor in zip(resultados_teste.items(), cores):
    estilo = "--" if "acoplado" in nome else "-"
    t_h = hora(R_b)
    t_m = tempo_min(R_b)

    if R_b["cfg"].get("T_AR_SERIE") is not None:
        h_s, t_s = R_b["cfg"]["T_AR_SERIE"]
        Ta_C = np.interp(t_h, h_s, t_s)
    else:
        Ta_C = R_b["Ta"][:, 1] - 273.15

    # (a) Distribuição de temperatura do ar na entrada da câmara
    axs[0, 0].plot(t_h, Ta_C, color=cor, ls=estilo, lw=2, label=nome)

    # (b) Curva de umidade média M(t)
    axs[0, 1].plot(
        t_m, umidade_media(R_b), color=cor, ls=estilo, lw=2, label=nome
    )

    # (c) Razão de umidade MR(t)
    axs[1, 0].plot(
        t_m, razao_umidade(R_b), color=cor, ls=estilo, lw=2, label=nome
    )

    # (d) Temperatura na superfície da fatia Ts(t)
    axs[1, 1].plot(
        t_m, R_b["Tm"][:, -1] - 273.15, color=cor, ls=estilo, lw=2, label=nome
    )

axs[0, 0].set(
    xlabel="Hora do dia (h)",
    ylabel="T_ar entrada câmara (°C)",
    title="(a) Distribuição de temperatura na saída do coletor",
)
axs[0, 1].set(
    xlabel="Tempo de secagem (min)",
    ylabel="M médio (kg/kg b.s.)",
    title="(b) Cinética de secagem (umidade em base seca)",
)
axs[1, 0].axhline(0.10, color="gray", ls=":", lw=1.2, label="Alvo MR = 0,10")
axs[1, 0].set(
    xlabel="Tempo de secagem (min)",
    ylabel="MR (-)",
    title="(c) Razão de umidade adimensional",
)
axs[1, 1].set(
    xlabel="Tempo de secagem (min)",
    ylabel="T_superfície (°C)",
    title="(d) Temperatura superficial do alimento",
)

for ax in axs.flat:
    ax.grid(True, ls="--", alpha=0.5)
    ax.legend(fontsize=8)

plt.tight_layout()
plt.show()