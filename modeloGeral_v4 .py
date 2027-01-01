# Modelo geral do secador — v4

Modelo do secador solar (coletor + câmara de secagem) com o material validado contra Karim & Hawlader (2005), comparado lado a lado com as Figs. 5 a 13 de Hatami et al. (2020).

## Organização

1. Bibliotecas e parâmetros
2. Funções do modelo
3. Verificação contra Karim & Hawlader
4. Resultados lado a lado com as Figs. 5–13 de Hatami
5. Peso de cada correção
6. Sensibilidade
7. Conclusões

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

"""# 3. Verificação: o simulador reproduz Karim & Hawlader?

O simulador roda com o ar da câmara **imposto** nas condições da Fig. 3 de K&H: 60 °C, UR 15 %, 0,7 m/s, M₀ = 3,874, M_e = 0,20, 500 min, com as fatias de 4 mm de K&H. O coletor continua sendo calculado, mas não afeta o material neste teste. A variante de difusividade é mostrada junto.
"""

KH_TABELA3 = np.array([
    [0, 3.874], [20, 3.189], [40, 2.738], [60, 2.088], [75, 1.763],
    [110, 1.246], [145, 0.935], [175, 0.764], [200, 0.720], [225, 0.512],
    [250, 0.453], [275, 0.403], [300, 0.347], [325, 0.323], [350, 0.307],
    [375, 0.292], [400, 0.279], [425, 0.271], [450, 0.247], [475, 0.239],
    [500, 0.241],
])

CONDICOES_KH = dict(
    AR_MATERIAL_C=60.0,
    RH_AR=0.15,
    V_cam=0.7,
    M0=3.874,
    Me=0.20,
    PROPS_AR="coolprop",
    T_prop=333.15,
    ro_a=1.06,
    tn=9 * 3600 + 500 * 60,
    b_mat=2e-3,              # fatias de 4 mm de K&H, duas faces
    nb=7,
)

R_kh = simular(CFG, **CONDICOES_KH)
R_kh_var = simular(CFG, **CONDICOES_KH, **VARIANTE_D)

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(tempo_min(R_kh), umidade_media(R_kh), lw=2, label="modelo geral (D de K&H)")
ax.plot(tempo_min(R_kh_var), umidade_media(R_kh_var), lw=2, ls="--", label="variante: D da Fig. 9")
ax.plot(KH_TABELA3[:, 0], KH_TABELA3[:, 1], "ko", label="K&H, Tabela 3 (experimento)")
ax.set_xlabel("Tempo (min)")
ax.set_ylabel("M médio (kg/kg b.s.)")
ax.set_title("Comparação entre o modelo de Karim e Hawlander com o simulador (Verificação — 60 °C, 15 % UR, 0,7 m/s)")
ax.grid(True, ls="--", alpha=0.6)
ax.legend()
plt.show()

linhas = {}

for nome, Rk in (("modelo geral (D de K&H)", R_kh), ("variante: D da Fig. 9", R_kh_var)):
    M_modelo = np.interp(KH_TABELA3[:, 0], tempo_min(Rk), umidade_media(Rk))
    erro_relativo = np.abs(M_modelo - KH_TABELA3[:, 1]) / KH_TABELA3[:, 1] * 100
    perdida, evaporada, erro_massa = balanco_massa(Rk)
    linhas[nome] = {
        "M aos 200 min (exp.: 0,72)": np.interp(200, tempo_min(Rk), umidade_media(Rk)),
        "erro médio contra a Tabela 3 (%)": erro_relativo.mean(),
        "erro do balanço de massa (%)": erro_massa,
    }

verificacao = pd.DataFrame(linhas)
verificacao

"""**Leitura:**
* O modelo geral, com as fatias de 4 mm de K&H, reproduz a Tabela 3 com erro médio de ~8 % (o modelo do próprio K&H tem ~6 %), com massa fechada.
* A variante seca rápido demais neste ensaio (M = 0,29 aos 200 min, contra 0,72 medido; erro de ~31 %). A lei da Fig. 9 foi obtida para a banana e as condições de Hatami, não para as de K&H.

# 4. Resultados lado a lado com as Figs. 5–13 de Hatami et al. (2020)

* **linha cheia** — modelo geral;
* **linha pontilhada** — variante com o D da Fig. 9 (só nas figuras do material);
* **linha tracejada** — curva-modelo do artigo (digitalizada);
* **marcadores** — pontos experimentais do artigo (digitalizados).

As vazões 0,016 / 0,041 / 0,082 kg/s correspondem a 0,4 / 1 / 2 m/s na câmara. As curvas e os pontos do artigo foram lidos das figuras do PDF (300 dpi), com incerteza de ~1 % da escala de cada eixo; nas Figs. 6a, 8a e 10a, alguns pontos experimentais sobrepostos ficaram de fora.

## 4.1 Dados digitalizados do artigo

Cada série é um par (x, y). Unidades: horas nas Figs. 5, 6a e 13; minutos nas Figs. 8a, 9, 10a e 11; m na Fig. 7a; m/s na Fig. 7b; MR na Fig. 12. Na Fig. 13, `Qrad_esq` está na escala do eixo esquerdo; o eixo direito vale 4,5 × o esquerdo.
"""

HATAMI = {
    "fig05": {
        "media_vidro": (
            [8.961, 9.113, 9.226, 9.454, 9.568, 9.719, 9.947, 10.1, 10.33, 10.48, 10.59, 10.86, 10.97, 11.12, 11.39, 11.5, 11.65, 11.92, 12.07, 12.18, 12.49, 12.6, 12.75, 12.87, 13.21, 13.32, 13.47, 13.82, 13.93, 14.08, 14.38, 14.54, 14.65, 14.99, 15.1, 15.26, 15.37, 15.64, 15.75, 15.9],
            [35.08, 36.61, 38.57, 39.7, 40.29, 40.98, 42.06, 42.7, 43.68, 44.27, 44.66, 45.59, 45.94, 46.33, 47.17, 47.41, 47.76, 48.34, 48.64, 48.84, 49.23, 49.38, 49.52, 49.57, 49.77, 49.82, 49.82, 49.72, 49.67, 49.52, 49.23, 49.03, 48.89, 48.25, 48, 47.71, 47.41, 46.72, 46.38, 45.89],
        ),
    },
    "fig06a": {
        "modelo_0.016": (
            [8.982, 9.14, 9.298, 9.456, 9.614, 9.772, 9.983, 10.14, 10.3, 10.46, 10.62, 10.77, 10.93, 11.09, 11.25, 11.41, 11.56, 11.72, 11.93, 12.09, 12.25, 12.41, 12.57, 12.72, 12.88, 13.04, 13.2, 13.36, 13.51, 13.72, 13.88, 14.04, 14.2, 14.36],
            [43.78, 45.25, 46.8, 48.28, 49.69, 51.1, 52.79, 53.86, 55.07, 56.01, 57.02, 57.9, 58.77, 59.51, 60.32, 60.85, 61.46, 61.8, 62.4, 62.74, 63.01, 63.21, 63.21, 63.34, 63.28, 63.21, 63.07, 62.8, 62.47, 62, 61.53, 60.99, 60.25, 59.64],
        ),
        "modelo_0.041": (
            [8.982, 9.192, 9.456, 9.667, 9.93, 10.14, 10.35, 10.62, 10.83, 11.09, 11.3, 11.56, 11.77, 11.99, 12.25, 12.46, 12.72, 12.93, 13.14, 13.41, 13.62, 13.88, 14.09, 14.57, 14.78, 15.04, 15.25, 15.52, 15.73, 15.94, 16.25, 16.47, 16.73, 16.94],
            [35.57, 36.71, 38.13, 39.27, 40.68, 41.69, 42.5, 43.57, 44.38, 45.32, 45.99, 46.67, 47.07, 47.47, 48.01, 48.15, 48.41, 48.48, 48.48, 48.48, 48.28, 48.01, 47.74, 46.94, 46.33, 45.73, 44.92, 44.11, 43.17, 42.36, 40.88, 39.88, 38.4, 37.32],
        ),
        "modelo_0.082": (
            [8.982, 9.245, 9.509, 9.772, 10.04, 10.3, 10.56, 10.83, 11.09, 11.35, 11.62, 11.88, 12.14, 12.41, 12.67, 12.93, 13.2, 13.51, 13.78, 14.04, 14.3, 14.57, 14.83, 15.09, 15.36, 15.62, 15.89, 16.15, 16.41, 16.68, 16.94, 17.2, 17.47, 17.73, 17.99],
            [32.68, 33.89, 35.1, 36.18, 37.19, 38.26, 39.07, 39.88, 40.61, 41.29, 41.83, 42.36, 42.83, 43.17, 43.44, 43.64, 43.78, 43.71, 43.71, 43.51, 43.3, 43.04, 42.7, 42.23, 41.69, 41.09, 40.41, 39.67, 38.8, 37.86, 36.85, 35.77, 34.63, 33.35, 32.14],
        ),
        "exp_0.016": (
            [8.985, 9.235, 9.486, 9.736, 9.985, 10.24, 10.48, 10.73, 10.99, 11.23, 11.48, 11.73, 11.99, 12.24, 12.49, 12.73, 12.99, 13.23, 13.49, 14.24, 14.49],
            [38.11, 41.99, 44.96, 47.81, 51.15, 53.05, 54.85, 56.26, 57.56, 58.19, 59.33, 60.57, 61.42, 61.7, 61.12, 61.33, 60.92, 61.72, 61.66, 60.99, 60.37],
        ),
        "exp_0.041": (
            [8.983, 9.243, 9.478, 9.741, 9.978, 10, 10.24, 10.48, 10.73, 10.99, 11.24, 11.48, 11.74, 11.99, 12.24, 12.48, 12.74, 12.98, 13.24, 13.49, 13.73, 13.98, 14.24, 14.49, 14.74, 14.99, 15.24, 15.49, 15.74, 15.99, 16.24, 16.48, 16.74],
            [32.37, 33.31, 35.57, 35.46, 37.6, 36.62, 39, 40.74, 42.64, 44.25, 44.98, 44.59, 45.35, 45.59, 45.07, 45.33, 45.47, 45.44, 44.54, 45, 46.26, 46, 46.29, 47.71, 47.27, 46.55, 45.78, 44.98, 44.3, 44.13, 43.89, 43.86, 42.93],
        ),
        "exp_0.082": (
            [9, 9.25, 9.5, 9.75, 10, 10.25, 10.5, 10.75, 11, 11.25, 11.5, 11.75, 12, 12.25, 12.5, 12.75, 13, 13.25, 13.5, 13.75, 14, 14.25, 14.5, 14.75, 15, 15.25, 15.5, 15.75, 16, 16.25, 16.5, 16.75, 17.25, 17.5, 17.75, 18],
            [29.05, 30.33, 29.92, 31.27, 32.81, 34.02, 33.42, 35.37, 36.24, 37.19, 38.73, 38.46, 38.66, 39, 38.26, 39.2, 39.47, 39.61, 39.4, 39.88, 39.61, 39.2, 39.07, 38.93, 38.8, 39.14, 38.93, 38.53, 38.73, 37.72, 37.32, 36.85, 36.51, 35.84, 35.17, 34.36],
        ),
    },
    "fig07a": {
        "T_ar_vs_L": (
            [1.002, 1.166, 1.312, 1.477, 1.641, 1.787, 1.952, 2.098, 2.262, 2.427, 2.573, 2.738, 2.902, 3.048, 3.213, 3.359, 3.523, 3.688, 3.834, 3.998],
            [44.84, 46.11, 47.18, 48.52, 49.72, 50.92, 52.33, 53.46, 54.8, 56.2, 57.34, 58.74, 59.88, 60.88, 62.22, 63.49, 64.76, 66.16, 67.3, 68.7],
        ),
    },
    "fig07b": {
        "T_ar_vs_V": (
            [0.3907, 0.5334, 0.6557, 0.7984, 0.9411, 1.063, 1.206, 1.349, 1.471, 1.614, 1.736, 1.879, 2.022, 2.144, 2.287, 2.429, 2.552, 2.694, 2.837, 2.959, 3.102, 3.245, 3.367, 3.51, 3.652, 3.775, 3.917, 4.04, 4.182, 4.325, 4.447, 4.59, 4.733, 4.855, 4.998],
            [52.42, 49.75, 47.51, 44.88, 43.23, 42.26, 41.53, 40.99, 40.7, 40.36, 40.17, 39.92, 39.63, 39.39, 39.14, 39, 38.9, 38.75, 38.71, 38.61, 38.51, 38.56, 38.37, 38.32, 38.22, 38.17, 38.12, 38.07, 38.03, 37.98, 37.93, 37.83, 37.78, 37.73, 37.68],
        ),
    },
    "fig08a": {
        "modelo_0.4": (
            [2.491, 13.17, 23.84, 34.52, 45.2, 55.87, 66.55, 77.22, 87.9, 96.44, 107.1, 117.8, 128.5, 139.1, 149.8, 160.5, 171.2, 181.9, 192.5, 203.2, 213.9, 224.6, 235.2, 245.9, 256.6, 267.3, 275.8, 286.5, 297.2, 307.8, 318.5, 329.2, 339.9, 350.5, 361.2],
            [36.14, 41.16, 43.55, 45.21, 46.92, 48.64, 50.17, 51.64, 53.05, 54.15, 55.44, 56.6, 57.7, 58.74, 59.66, 60.58, 61.32, 61.99, 62.6, 63.15, 63.58, 64.01, 64.26, 64.44, 64.56, 64.56, 64.56, 64.44, 64.26, 63.95, 63.64, 63.15, 62.66, 62.05, 61.44],
        ),
        "modelo_1": (
            [2.491, 15.3, 28.11, 40.93, 53.74, 66.55, 79.36, 92.17, 105, 117.8, 130.6, 143.4, 156.2, 169, 181.9, 194.7, 207.5, 220.3, 231, 243.8, 256.6, 269.4, 282.2, 295, 307.8, 320.6, 333.5, 346.3, 359.1, 371.9, 384.7, 397.5, 410.3, 423.1, 435.9],
            [30.38, 31.67, 33.02, 34.36, 35.59, 36.81, 37.92, 39.02, 40, 40.92, 41.84, 42.63, 43.43, 44.17, 44.78, 45.45, 45.94, 46.37, 46.74, 47.11, 47.41, 47.66, 47.9, 48.02, 48.02, 48.02, 48.02, 47.96, 47.72, 47.47, 47.23, 46.86, 46.49, 46, 45.51],
        ),
        "modelo_2": (
            [11.03, 25.98, 40.93, 55.87, 70.82, 85.77, 98.58, 113.5, 128.5, 145.6, 162.6, 177.6, 192.5, 207.5, 222.4, 237.4, 252.3, 267.3, 280.1, 295, 310, 324.9, 339.9, 354.8, 369.8, 384.7, 399.6, 416.7, 431.7, 444.5, 461.6, 478.6, 493.6, 510.7, 525.6],
            [29.83, 30.93, 31.91, 32.77, 33.69, 34.3, 35.22, 35.96, 36.57, 37.43, 37.98, 38.53, 39.02, 39.39, 39.88, 40.12, 40.43, 40.67, 40.74, 40.98, 41.1, 41.04, 41.1, 41.1, 40.98, 40.86, 40.67, 40.43, 39.94, 39.82, 39.26, 39.08, 38.35, 37.61, 37],
        ),
        "exp_0.4": (
            [0, 15, 60, 75, 90, 105, 120, 135, 150, 165, 180, 195, 225, 240, 255, 270, 285, 300, 330, 345],
            [34.98, 35.83, 43.8, 47.41, 50.29, 52.92, 55.44, 58.13, 59.6, 60.68, 62.3, 63.52, 62.85, 63.34, 63.46, 63.58, 63.83, 64.93, 64.07, 62.13],
        ),
        "exp_1": (
            [30, 45, 60, 75, 90, 105, 120, 135, 150, 165, 180, 195, 210, 225, 240, 255, 270, 285, 300, 315, 330, 345, 360, 375, 390, 405, 420, 435, 450],
            [31.5, 33.69, 34.92, 36.45, 37.79, 40.14, 42.21, 44.35, 46.13, 46.92, 48.02, 49.19, 49.62, 49.49, 49.62, 49.86, 48.88, 50.11, 51.21, 51.27, 50.9, 53.29, 52.43, 52.31, 52.01, 51.64, 51.21, 50.6, 49.98],
        ),
        "exp_2": (
            [60, 75, 90, 105, 120, 135, 150, 165, 180, 195, 210, 225, 240, 255, 270, 285, 300, 315, 330, 345, 360, 375, 390, 405, 420, 435, 450, 465, 480, 495, 510, 525],
            [30.51, 32.28, 33.87, 33.38, 35.59, 36.63, 37.79, 39.57, 39.57, 40, 41.1, 40, 41.23, 41.59, 41.96, 41.72, 42.45, 42.33, 41.84, 41.72, 41.47, 41.23, 41.47, 41.1, 40.61, 40.74, 39.57, 39.02, 38.53, 38.28, 37.92, 37.3],
        ),
    },
    "fig09": {
        "D_0.016": (
            [1.868, 19.8, 37.73, 55.67, 71.36, 89.29, 107.2, 125.2, 143.1, 161, 179, 194.6, 212.6, 230.5, 248.4, 266.4, 284.3, 302.2, 317.9, 335.9, 353.8, 371.7, 389.7, 407.6, 423.3, 441.2, 459.2, 477.1, 495, 513, 530.9, 546.6, 564.5, 582.4, 600.4],
            [4.07e-10, 4.48e-10, 4.88e-10, 5.28e-10, 5.62e-10, 6.01e-10, 6.37e-10, 6.69e-10, 7e-10, 7.27e-10, 7.51e-10, 7.67e-10, 7.84e-10, 7.95e-10, 8.01e-10, 8.04e-10, 8.03e-10, 7.95e-10, 7.86e-10, 7.7e-10, 7.51e-10, 7.29e-10, 7e-10, 6.71e-10, 6.43e-10, 6.07e-10, 5.68e-10, 5.3e-10, 4.9e-10, 4.5e-10, 4.04e-10, 3.74e-10, 3.34e-10, 2.95e-10, 2.58e-10],
        ),
        "D_0.041": (
            [1.868, 22.04, 39.98, 51.18, 69.12, 89.29, 109.5, 127.4, 147.6, 167.7, 176.7, 196.9, 214.8, 235, 246.2, 264.1, 286.6, 304.5, 315.7, 333.6, 351.6, 362.8, 382.9, 400.9, 423.3, 443.5, 463.6, 474.8, 492.8, 513, 533.1, 551.1, 571.2, 580.2, 600.4],
            [3.09e-10, 3.29e-10, 3.49e-10, 3.58e-10, 3.78e-10, 3.99e-10, 4.17e-10, 4.33e-10, 4.5e-10, 4.64e-10, 4.7e-10, 4.84e-10, 4.93e-10, 5.02e-10, 5.06e-10, 5.12e-10, 5.16e-10, 5.19e-10, 5.19e-10, 5.18e-10, 5.16e-10, 5.13e-10, 5.08e-10, 5.02e-10, 4.91e-10, 4.79e-10, 4.63e-10, 4.59e-10, 4.44e-10, 4.27e-10, 4.1e-10, 3.92e-10, 3.71e-10, 3.62e-10, 3.41e-10],
        ),
        "D_0.082": (
            [6.351, 24.28, 44.46, 62.39, 82.57, 100.5, 113.9, 127.4, 154.3, 165.5, 174.5, 199.1, 219.3, 246.2, 259.7, 273.1, 284.3, 293.3, 306.7, 317.9, 344.8, 365, 391.9, 412.1, 439, 450.2, 459.2, 472.6, 490.5, 517.4, 530.9, 544.3, 562.3, 582.4, 593.6],
            [3.01e-10, 3.13e-10, 3.26e-10, 3.37e-10, 3.49e-10, 3.58e-10, 3.67e-10, 3.72e-10, 3.84e-10, 3.9e-10, 3.92e-10, 4.04e-10, 4.1e-10, 4.15e-10, 4.18e-10, 4.21e-10, 4.23e-10, 4.23e-10, 4.24e-10, 4.26e-10, 4.26e-10, 4.26e-10, 4.21e-10, 4.18e-10, 4.13e-10, 4.07e-10, 4.05e-10, 3.99e-10, 3.95e-10, 3.83e-10, 3.77e-10, 3.69e-10, 3.61e-10, 3.5e-10, 3.43e-10],
        ),
    },
    "fig10a": {
        "modelo_0.4": (
            [0, 7.5, 15, 22.5, 30, 37.5, 45, 52.5, 60, 67.5, 75, 82.5, 90, 97.5, 105, 112.5, 120, 127.5, 135, 142.5, 150, 157.5, 165, 172.5, 180, 187.5, 195, 202.5, 210, 217.5, 225, 232.5, 240, 247.5, 255, 262.5, 270, 277.5, 285, 292.5, 300, 307.5, 315, 322.5, 330, 337.5, 345, 352.5, 360],
            [1, 0.9922, 0.9803, 0.9358, 0.872, 0.799, 0.7243, 0.6514, 0.5846, 0.5195, 0.465, 0.4094, 0.3622, 0.3193, 0.2817, 0.2458, 0.2166, 0.1899, 0.1665, 0.1456, 0.1285, 0.1122, 0.0993, 0.088, 0.0789, 0.0708, 0.0642, 0.0587, 0.0539, 0.0502, 0.0468, 0.0435, 0.0414, 0.0399, 0.0376, 0.0362, 0.0351, 0.0343, 0.0318, 0.0309, 0.0301, 0.0293, 0.0293, 0.0293, 0.0293, 0.0293, 0.0284, 0.0284, 0.0276],
        ),
        "modelo_1": (
            [0, 7.5, 15, 22.5, 30, 37.5, 45, 52.5, 60, 67.5, 75, 82.5, 90, 97.5, 105, 112.5, 120, 127.5, 135, 142.5, 150, 157.5, 165, 172.5, 180, 187.5, 195, 202.5, 210, 217.5, 225, 232.5, 240, 247.5, 255, 262.5, 270, 277.5, 285, 292.5, 300, 307.5, 315, 322.5, 330, 337.5, 345, 352.5, 360, 367.5, 375, 382.5, 390, 397.5, 405, 412.5, 420, 427.5],
            [1, 0.9947, 0.9703, 0.962, 0.9254, 0.8832, 0.8354, 0.7872, 0.7367, 0.6845, 0.6356, 0.5886, 0.5429, 0.5017, 0.4624, 0.4265, 0.3912, 0.3597, 0.3298, 0.3021, 0.276, 0.2535, 0.2322, 0.2126, 0.1955, 0.1775, 0.1631, 0.1499, 0.1372, 0.1269, 0.1162, 0.1079, 0.0995, 0.0926, 0.0853, 0.0803, 0.0745, 0.0701, 0.0644, 0.0613, 0.0582, 0.0552, 0.0519, 0.0502, 0.0474, 0.0459, 0.0443, 0.0427, 0.0391, 0.0385, 0.0385, 0.0385, 0.0368, 0.036, 0.0351, 0.0343, 0.0343, 0.0343],
        ),
        "modelo_2": (
            [0, 7.5, 15, 22.5, 30, 37.5, 45, 52.5, 60, 67.5, 75, 82.5, 90, 97.5, 105, 112.5, 120, 127.5, 135, 142.5, 150, 157.5, 165, 172.5, 180, 187.5, 195, 202.5, 210, 217.5, 225, 232.5, 240, 247.5, 255, 262.5, 270, 277.5, 285, 292.5, 300, 307.5, 315, 322.5, 330, 337.5, 345, 352.5, 360, 367.5, 375, 382.5, 390, 397.5, 405, 412.5, 420, 427.5, 435, 442.5, 450, 457.5, 465, 472.5, 480, 487.5, 495, 502.5, 510, 517.5],
            [1, 0.9979, 0.9941, 0.9766, 0.9455, 0.9083, 0.8611, 0.8142, 0.7668, 0.7179, 0.6724, 0.6286, 0.5864, 0.5468, 0.5093, 0.475, 0.4424, 0.4107, 0.3823, 0.3547, 0.3301, 0.3064, 0.2841, 0.2645, 0.2448, 0.2286, 0.2107, 0.196, 0.1822, 0.1693, 0.158, 0.1474, 0.1367, 0.1278, 0.1188, 0.1115, 0.1046, 0.0979, 0.0928, 0.0873, 0.0825, 0.0778, 0.0728, 0.0694, 0.0661, 0.0627, 0.0602, 0.0577, 0.0552, 0.0527, 0.0504, 0.0489, 0.0477, 0.0452, 0.0446, 0.0427, 0.0427, 0.041, 0.0401, 0.0393, 0.0385, 0.0376, 0.0376, 0.0368, 0.036, 0.0351, 0.0351, 0.0351, 0.0343, 0.0343],
        ),
        "exp_0.4": (
            [15, 30, 45, 75, 90, 105, 120, 135, 150, 165, 180, 240, 255, 270, 285, 300, 315, 330, 360, 435],
            [0.976, 0.823, 0.689, 0.454, 0.355, 0.264, 0.183, 0.12, 0.0795, 0.056, 0.046, 0.0326, 0.0284, 0.0268, 0.0251, 0.0234, 0.0226, 0.0217, 0.0214, 0.0276],
        ),
        "exp_1": (
            [0, 15, 45, 75, 90, 105, 120, 135, 150, 165, 180, 195, 210, 225, 240, 255, 270, 285, 300, 315, 330, 375, 390, 405, 420, 435, 450],
            [0.995, 0.925, 0.664, 0.503, 0.426, 0.364, 0.308, 0.257, 0.197, 0.147, 0.0987, 0.0719, 0.0401, 0.0284, 0.0201, 0.0159, 0.0151, 0.0134, 0.0125, 0.0117, 0.0109, 0.00836, 0.0092, 0.00836, 0.00836, 0.00836, 0.00836],
        ),
        "exp_2": (
            [15, 30, 45, 120, 135, 150, 165, 180, 195, 210, 225, 255, 330, 345, 375, 390, 405, 465, 480, 510, 525],
            [0.877, 0.724, 0.624, 0.341, 0.305, 0.252, 0.245, 0.193, 0.136, 0.127, 0.097, 0.0654, 0.0415, 0.0385, 0.0255, 0.0148, 0.0187, 0.0146, 0.0231, 0.0103, 0.0117],
        ),
    },
    "fig11": {
        "X0": (
            [3.529, 9.882, 16.23, 22.59, 28.94, 33.18, 39.53, 45.88, 52.23, 58.59, 64.94, 71.29, 77.65, 84, 88.23, 94.59, 100.9, 107.3, 113.6, 120, 126.4, 132.7, 139.1, 143.3, 149.6, 156, 162.4, 168.7, 175.1, 181.4, 187.8, 192, 198.4, 204.7, 211.1, 217.4, 223.8, 230.1, 236.5, 242.8, 247.1, 253.4, 259.8, 270.4, 300],
            [3.474, 3.446, 3.356, 3.19, 2.997, 2.858, 2.637, 2.423, 2.222, 2.036, 1.856, 1.69, 1.531, 1.393, 1.303, 1.179, 1.068, 0.9712, 0.8813, 0.7984, 0.7224, 0.6601, 0.5979, 0.5634, 0.515, 0.4735, 0.432, 0.3975, 0.3698, 0.3491, 0.3214, 0.3145, 0.2938, 0.2799, 0.2661, 0.2592, 0.2592, 0.2523, 0.2454, 0.2454, 0.2385, 0.2385, 0.2385, 0.2316, 0.2246],
        ),
        "X1": (
            [3.529, 9.882, 16.23, 22.59, 28.94, 35.29, 39.53, 45.88, 52.23, 58.59, 64.94, 71.29, 77.65, 84, 90.35, 96.71, 103.1, 107.3, 113.6, 120, 126.4, 132.7, 139.1, 145.4, 151.8, 158.1, 164.5, 170.8, 175.1, 181.4, 187.8, 194.1, 200.5, 206.8, 213.2, 219.5, 225.9, 232.2, 238.6, 242.8, 249.2, 255.5, 266.1, 272.5, 278.8],
            [3.287, 2.727, 2.388, 2.132, 1.918, 1.752, 1.656, 1.517, 1.393, 1.275, 1.172, 1.075, 0.985, 0.9021, 0.8191, 0.75, 0.6878, 0.6532, 0.5979, 0.5495, 0.5011, 0.4666, 0.432, 0.3975, 0.3698, 0.3491, 0.3283, 0.3076, 0.2938, 0.2799, 0.2661, 0.2592, 0.2523, 0.2454, 0.2454, 0.2385, 0.2385, 0.2385, 0.2316, 0.2316, 0.2316, 0.2316, 0.2246, 0.2246, 0.2246],
        ),
        "X2": (
            [1.412, 14.12, 28.94, 41.65, 56.47, 69.18, 84, 96.71, 109.4, 124.2, 136.9, 151.8, 164.5, 179.3, 192, 204.7, 219.5, 232.2, 247.1, 259.8, 274.6, 287.3, 302.1, 314.8, 327.5, 342.4, 355.1, 369.9, 382.6, 397.4, 410.1, 422.8, 437.6, 450.4, 465.2, 477.9, 492.7, 505.4, 518.1, 532.9, 545.6, 560.5, 573.2, 588, 600.7],
            [3.093, 1.49, 1.116, 0.9366, 0.7846, 0.674, 0.5634, 0.4873, 0.4182, 0.3629, 0.3214, 0.2869, 0.2592, 0.2385, 0.2246, 0.2177, 0.2039, 0.2039, 0.197, 0.197, 0.1901, 0.1901, 0.1901, 0.1901, 0.1901, 0.1901, 0.1901, 0.1901, 0.1832, 0.1832, 0.1832, 0.1832, 0.1832, 0.1832, 0.1832, 0.1832, 0.1832, 0.1832, 0.1832, 0.1832, 0.1832, 0.1832, 0.1832, 0.1832, 0.1901],
        ),
    },
    "fig12": {
        "0.016": (
            [0.032, 0.046, 0.061, 0.075, 0.089, 0.107, 0.125, 0.14, 0.158, 0.19, 0.219, 0.237, 0.269, 0.295, 0.313, 0.341, 0.374, 0.392, 0.41, 0.428, 0.446, 0.464, 0.482, 0.5, 0.518, 0.536, 0.554, 0.572, 0.593, 0.622, 0.644, 0.665, 0.705, 0.726, 0.752, 0.78, 0.795, 0.813, 0.831, 0.852],
            [0.00017, 0.00057, 0.00098, 0.00134, 0.0017, 0.00213, 0.00254, 0.00287, 0.00323, 0.0039, 0.00448, 0.00481, 0.00538, 0.00582, 0.00613, 0.00658, 0.00701, 0.00732, 0.00761, 0.0079, 0.00816, 0.00842, 0.00869, 0.00895, 0.00921, 0.0095, 0.00986, 0.01027, 0.01065, 0.01134, 0.01163, 0.01182, 0.01177, 0.01235, 0.0113, 0.01079, 0.01067, 0.01041, 0.01017, 0.00991],
        ),
        "0.041": (
            [0.032, 0.05, 0.064, 0.097, 0.115, 0.143, 0.161, 0.194, 0.212, 0.241, 0.259, 0.277, 0.305, 0.323, 0.356, 0.37, 0.388, 0.421, 0.435, 0.467, 0.485, 0.503, 0.532, 0.55, 0.582, 0.597, 0.615, 0.647, 0.662, 0.69, 0.708, 0.741, 0.759, 0.777, 0.806, 0.82, 0.845, 0.863, 0.885, 0.903],
            [0.00012, 0.00043, 0.00062, 0.00122, 0.00146, 0.00194, 0.0022, 0.00268, 0.00292, 0.00333, 0.00357, 0.00371, 0.00414, 0.00436, 0.00474, 0.00491, 0.00507, 0.00548, 0.00565, 0.00601, 0.0062, 0.00634, 0.0067, 0.00692, 0.0073, 0.00747, 0.00768, 0.00811, 0.0084, 0.009, 0.00931, 0.00964, 0.00964, 0.00945, 0.00895, 0.00864, 0.00799, 0.00751, 0.00696, 0.00656],
        ),
        "0.082": (
            [0.032, 0.057, 0.082, 0.104, 0.129, 0.154, 0.179, 0.201, 0.226, 0.255, 0.28, 0.302, 0.327, 0.352, 0.377, 0.403, 0.424, 0.449, 0.475, 0.5, 0.521, 0.546, 0.572, 0.597, 0.618, 0.644, 0.669, 0.694, 0.723, 0.744, 0.77, 0.795, 0.82, 0.842, 0.867, 0.892, 0.917, 0.939, 0.964, 0.989],
            [0.0001, 0.00045, 0.00084, 0.00115, 0.00148, 0.00184, 0.00218, 0.00244, 0.00278, 0.00314, 0.00342, 0.00369, 0.00397, 0.00426, 0.00452, 0.00479, 0.00503, 0.00529, 0.00553, 0.00579, 0.00598, 0.00622, 0.00644, 0.00663, 0.0068, 0.00696, 0.00713, 0.00723, 0.0073, 0.00732, 0.00732, 0.00723, 0.00696, 0.00665, 0.00617, 0.00558, 0.00483, 0.00392, 0.00244, 0.00089],
        ),
    },
    "fig13": {
        "Qa_0.016": (
            [9.128, 9.441, 9.558, 9.793, 10.03, 10.22, 10.54, 10.65, 10.85, 11.2, 11.32, 11.63, 12.06, 12.18, 12.3, 12.73, 12.96, 13.12, 13.35, 13.7, 13.82, 14.02, 14.37, 14.49, 14.88, 15.07, 15.27, 15.39, 15.7, 15.86, 16.05, 16.29, 16.44, 16.6, 16.75],
            [214.4, 240.6, 250.4, 267.5, 283.4, 294.4, 311.5, 316.9, 325.5, 338.3, 341.4, 347.5, 352.4, 353, 353, 348.7, 345, 341.4, 334, 321.2, 315.7, 304.7, 285.8, 278.5, 250.4, 234.5, 218, 207, 176.5, 158.2, 138.6, 109.9, 92.82, 70.23, 52.52],
        ),
        "Qa_0.041": (
            [9.089, 9.323, 9.558, 9.754, 9.988, 10.26, 10.42, 10.69, 10.85, 11.12, 11.28, 11.63, 11.79, 12.1, 12.26, 12.61, 12.77, 13.08, 13.23, 13.51, 13.7, 13.94, 14.21, 14.37, 14.64, 14.88, 15.07, 15.23, 15.5, 15.7, 15.93, 16.13, 16.36, 16.56, 16.75],
            [209.5, 226.6, 243.7, 255.9, 269.9, 285.2, 292.5, 304.1, 309, 319.4, 323.1, 329.2, 330.4, 332.2, 332.2, 330.4, 327.9, 321.8, 316.9, 307.8, 299.8, 288.9, 274.8, 266.3, 247.9, 231.5, 213.7, 203.4, 178.9, 159.4, 136.2, 115.4, 89.77, 66.56, 42.14],
        ),
        "Qa_0.082": (
            [8.971, 9.089, 9.402, 9.597, 9.714, 10.07, 10.3, 10.42, 10.69, 10.93, 11.2, 11.47, 11.59, 11.9, 12.18, 12.45, 12.77, 12.88, 13.16, 13.47, 13.7, 13.94, 14.29, 14.53, 14.72, 14.96, 15.11, 15.31, 15.58, 15.78, 16.01, 16.17, 16.32, 16.56, 16.72],
            [201.5, 206.4, 226, 238.2, 243.1, 263.2, 273, 276.6, 285.8, 293.7, 301.1, 302.9, 304.1, 307.8, 309.6, 305.3, 301.1, 299.2, 291.9, 280.9, 273, 261.4, 240.6, 229, 217.4, 202.1, 188.7, 171, 149.6, 132.5, 106.9, 92.82, 76.34, 48.85, 30.53],
        ),
        "Qrad_esq": (
            [8.971, 9.167, 9.402, 9.597, 9.793, 9.988, 10.22, 10.42, 10.61, 10.81, 11.04, 11.24, 11.44, 11.63, 11.87, 12.06, 12.26, 12.45, 12.69, 12.88, 13.08, 13.27, 13.51, 13.7, 13.9, 14.1, 14.33, 14.53, 14.72, 14.92, 15.15, 15.35, 15.54, 15.74, 15.97, 16.17, 16.36, 16.56, 16.79, 16.99],
            [205.8, 226, 247.9, 265, 280.9, 296.2, 312.1, 324.3, 334.7, 344.4, 354.8, 361.5, 367.6, 371.9, 376.2, 378, 378.6, 378, 376.2, 373.1, 368.9, 363.4, 355.4, 347.5, 337.7, 327.3, 313.3, 299.8, 285.8, 269.9, 249.8, 231.5, 211.9, 191.1, 164.9, 141.7, 116.6, 90.99, 58.63, 29.92],
        ),
    },
}

"""## 4.2 Funções de apoio aos gráficos"""

PASTA_FIGURAS = Path("figuras_hatami")

VAZOES = [0.016, 0.041, 0.082]
VELOCIDADES = {0.016: "0.4", 0.041: "1", 0.082: "2"}
CORES = {0.016: "tab:red", 0.041: "tab:purple", 0.082: "tab:orange"}


def mostrar_original(ax, numero):
    """Desenha a figura original do artigo no eixo ax."""
    arquivo = PASTA_FIGURAS / f"hatami_fig{numero:02d}.png"
    ax.axis("off")

    if arquivo.exists():
        ax.imshow(plt.imread(arquivo))
    else:
        ax.text(0.5, 0.5, f"{arquivo} não encontrado", ha="center", va="center")

    ax.set_title(f"Hatami et al. (2020) — Fig. {numero}")


def acabamento(ax, xlabel, ylabel, titulo):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(titulo)
    ax.grid(True, ls="--", alpha=0.5)
    ax.legend(fontsize=8)


def figura_simples(numero, largura=15, altura=6):
    """Original à esquerda, um gráfico à direita."""
    fig, (ax_img, ax) = plt.subplots(1, 2, figsize=(largura, altura),
                                     gridspec_kw=dict(width_ratios=[1, 1.15]))
    mostrar_original(ax_img, numero)
    return fig, ax


def figura_dupla(numero, largura=15, altura=11):
    """Original à esquerda, gráficos (a) e (b) empilhados à direita."""
    fig = plt.figure(figsize=(largura, altura))
    grade = fig.add_gridspec(2, 2, width_ratios=[1, 1.15])

    ax_img = fig.add_subplot(grade[:, 0])
    ax_a = fig.add_subplot(grade[0, 1])
    ax_b = fig.add_subplot(grade[1, 1])

    mostrar_original(ax_img, numero)
    return fig, ax_a, ax_b


def ajuste_pela_origem(experimental, modelo):
    """Reta y = a·x e R², como nas Figs. 6b, 8b e 10b do artigo."""
    x = np.asarray(experimental)
    y = np.asarray(modelo)
    a = np.sum(x * y) / np.sum(x * x)
    r2 = 1 - np.sum((y - a * x) ** 2) / np.sum((y - y.mean()) ** 2)
    return a, r2


def dispersao(ax, pares, titulo):
    """Modelo × experimento. pares = {rótulo: (experimental, modelo, marcador)}."""
    limites = []

    for rotulo, (experimental, modelo, marcador) in pares.items():
        a, r2 = ajuste_pela_origem(experimental, modelo)
        linha, = ax.plot(experimental, modelo, marcador, ms=5, label=f"{rotulo}: y = {a:.3f}x, R² = {r2:.3f}")
        limites.extend([min(experimental), max(experimental)])

    x = np.array([min(limites), max(limites)])
    ax.plot(x, x, "k-", lw=1, label="y = x")

    ax.set_xlabel("Experimental (artigo)")
    ax.set_ylabel("Modelo")
    ax.set_title(titulo)
    ax.grid(True, ls="--", alpha=0.5)
    ax.legend(fontsize=8)

"""## 4.3 Simulações

Três vazões, das 9 h às 19 h, com o modelo geral e com a variante de difusividade.
"""

print(f"Conferindo se os modelos são produzidos a diferentes vazões mássicas \n")

res = {}
res_var = {}

for vazao in VAZOES:
    res[vazao] = simular(CFG, m_dot=vazao)
    res_var[vazao] = simular(CFG, m_dot=vazao, **VARIANTE_D)
    print(f"{vazao} kg/s: modelo geral {res[vazao]['situacao']} | variante {res_var[vazao]['situacao']}")

R = res[0.016]

print(f"\nValores das variáveis à diferentes vazões mássicas")

linhas = {}

for vazao in VAZOES:
    c = res[vazao]["coef"]
    linhas[f"ṁ = {vazao} kg/s"] = dict(res[vazao]["estab"])
    linhas[f"ṁ = {vazao} kg/s"]["V câmara (m/s)"] = c["V"]
    linhas[f"ṁ = {vazao} kg/s"]["h_ga (W/m²K)"] = c["h_ga"]
    linhas[f"ṁ = {vazao} kg/s"]["h_gam (W/m²K)"] = c["h_gam"]
    linhas[f"ṁ = {vazao} kg/s"]["h_ma (W/m²K)"] = c["h_ma"]
    linhas[f"ṁ = {vazao} kg/s"]["h_m (m/s)"] = c["h_m"]

pd.DataFrame(linhas)

"""## 4.4 Fig. 5 — Temperatura média do vidro para várias espessuras

Média de T_g na espessura do vidro, na saída do coletor, com 0,016 kg/s. A espessura de 1 mm usa 3 nós e dt = 0,02 s.
"""

ESPESSURAS = {
    1: dict(delta_g=1e-3, nz=3, dt=0.02),
    2: dict(delta_g=2e-3, nz=3),
    3: dict(delta_g=3e-3, nz=4),
    4: dict(delta_g=4e-3, nz=5),
}

res_vidro = {}

for mm, mudanca in ESPESSURAS.items():
    res_vidro[mm] = simular(CFG, m_dot=0.016, tn=16 * 3600, **mudanca)

fig, ax = plt.subplots(figsize=(8, 5))

for mm, Rk in res_vidro.items():
    T_media = Rk["Tg"].mean(axis=1) - 273.15
    ax.plot(hora(Rk), T_media, lw=2, label=f"modelo geral, {mm} mm")

ax.plot(*HATAMI["fig05"]["media_vidro"], "k--", lw=1.5, label="artigo (curvas de 1–4 mm sobrepostas)")

ax.set_xlim(8, 18)
ax.set_ylim(bottom=30)
acabamento(ax, "Hora", "Temperatura do vidro (°C)", "Valor para a temperatura média do Vidro para diferentes espessura (Fig. 5)")
plt.tight_layout()
plt.show()

"""## 4.5 Fig. 6 — Temperatura do ar na saída do coletor

(b): modelo interpolado nos instantes dos pontos experimentais do artigo, nas três vazões.
"""

fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(14, 6))

exp_6 = []
mod_6 = []

for vazao in VAZOES:
    Rk = res[vazao]
    T_saida = Rk["Ta"][:, 1] - 273.15
    horas_exp, T_exp = HATAMI["fig06a"][f"exp_{vazao}"]

    ax_a.plot(hora(Rk), T_saida, "-", color=CORES[vazao], lw=2, label=f"modelo geral {vazao} kg/s")
    ax_a.plot(*HATAMI["fig06a"][f"modelo_{vazao}"], "--", color=CORES[vazao], lw=1.5)
    ax_a.plot(horas_exp, T_exp, "o", color=CORES[vazao], ms=4)

    exp_6.extend(T_exp)
    mod_6.extend(np.interp(horas_exp, hora(Rk), T_saida))

ax_a.set_xlim(8, 19)
ax_a.set_ylim(0, 80)
acabamento(ax_a, "Hora", "Temperatura do ar (°C)", "Temperatura do ar na saída do Coletor [Fig. 6a (tracejado e pontos: artigo)]")

dispersao(ax_b, {"modelo geral": (exp_6, mod_6, "D")}, "Modelo vs Dados Experimentais (Fig. 6b)")

plt.tight_layout()
plt.show()

"""## 4.6 Fig. 7 — Efeito do comprimento do coletor e da velocidade do ar

O artigo não define o valor plotado; aqui é a **média da temperatura do ar na saída das 9 h às 16 h**.
(a): L = 1 a 4 m com 0,016 kg/s. (b): V = 0,4 a 5 m/s com L = 2 m, com ṁ = ρ_a·V·A_cam; o passo de tempo é reduzido nas vazões altas (CFL).
"""

COMPRIMENTOS = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
VELOCIDADES_7B = [0.4, 0.6, 0.8, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]

T_media_L = []

for L in COMPRIMENTOS:
    Rk = simular(CFG, m_dot=0.016, L=L, tn=16 * 3600)
    T_media_L.append(Rk["Ta"][:, 1].mean() - 273.15)

T_media_V = []

for V in VELOCIDADES_7B:
    vazao = CFG["ro_a"] * V * CFG["A_cam"]
    passo = min(CFG["dt"], 0.05 * 0.1 / vazao)
    Rk = simular(CFG, m_dot=vazao, dt=passo, tn=16 * 3600)
    T_media_V.append(Rk["Ta"][:, 1].mean() - 273.15)

fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(14, 6))

ax_a.plot(COMPRIMENTOS, T_media_L, "o-", color="tab:blue", lw=2, label="modelo geral")
ax_a.plot(*HATAMI["fig07a"]["T_ar_vs_L"], "k--", lw=1.5, label="artigo")
ax_a.set_xlim(0, 5)
ax_a.set_ylim(bottom=30)
acabamento(ax_a, "Comprimento (m)", "Temperatura do ar (°C)", "Efeito do Comprimento do Coletor na velocidade do ar (Fig. 7a)")

ax_b.plot(VELOCIDADES_7B, T_media_V, "o-", color="tab:blue", lw=2, label="modelo geral")
ax_b.plot(*HATAMI["fig07b"]["T_ar_vs_V"], "k--", lw=1.5, label="artigo")
ax_b.set_xlim(0, 6)
ax_b.set_ylim(bottom=30)
acabamento(ax_b, "Velocidade do ar (m/s)", "T média na saída (°C)", "Efeito da Velocidade do Ar na Temperatura de saida (Fig. 7b)")

plt.tight_layout()
plt.show()

"""## 4.7 Fig. 8 — Temperatura do material (pontos experimentais: ar da câmara)

Os pontos experimentais da Fig. 8a são a temperatura do **ar na câmara** (Hatami et al., 2017; ver `Validacao_Hatami`, item I5). Por isso, aqui eles são comparados com o ar do modelo, que entra na câmara com a temperatura de saída do coletor. A temperatura da superfície da fatia aparece separada, para comparação com a curva-modelo do artigo (tracejada). Tempo contado a partir das 9 h.
"""

fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(14, 6))

exp_8 = []
mod_8 = []

for vazao in VAZOES:
    V = VELOCIDADES[vazao]
    t_exp, T_exp = HATAMI["fig08a"][f"exp_{V}"]

    t_mod = tempo_min(res[vazao])
    T_ar = res[vazao]["Ta"][:, 1] - 273.15
    T_sup = res[vazao]["Tm"][:, -1] - 273.15
    T_sup_var = res_var[vazao]["Tm"][:, -1] - 273.15

    ax_a.plot(t_mod, T_ar, "-", color=CORES[vazao], lw=2, label=f"ar da câmara, modelo geral {V} m/s")
    ax_a.plot(t_mod, T_sup, "-.", color=CORES[vazao], lw=1.5)
    ax_a.plot(t_mod, T_sup_var, ":", color=CORES[vazao], lw=1.5)
    ax_a.plot(*HATAMI["fig08a"][f"modelo_{V}"], "--", color=CORES[vazao], lw=1.5)
    ax_a.plot(t_exp, T_exp, "o", color=CORES[vazao], ms=4)

    exp_8.extend(T_exp)
    mod_8.extend(np.interp(t_exp, t_mod, T_ar))

ax_a.set_xlim(0, 600)
ax_a.set_ylim(0, 80)
acabamento(ax_a, "Tempo (min)", "Temperatura (°C)",
           "Comparação das Temperaturas do Ar na câmara\n [Fig. 8a — cheia: ar; traço-ponto: superfície; pontilhada: superfície, variante]")

dispersao(ax_b, {"ar da câmara, modelo geral": (exp_8, mod_8, "D")}, "Validação do Modelo [Fig. 8b (pontos: ar da câmara)]")

plt.tight_layout()
plt.show()

"""## 4.8 Fig. 9 — Coeficiente de difusão

D calculado com a lei e a temperatura usadas em cada simulação: no modelo geral, a lei de K&H na temperatura do ar que sai do coletor; na variante, a lei da Fig. 9 na temperatura média da fatia.
"""

fig, ax = plt.subplots(figsize=(8, 5))

for vazao in VAZOES:
    ax.plot(tempo_min(res[vazao]), difusividade_registrada(res[vazao]), "-", color=CORES[vazao], lw=2,
            label=f"modelo geral {vazao} kg/s")
    ax.plot(tempo_min(res_var[vazao]), difusividade_registrada(res_var[vazao]), ":", color=CORES[vazao], lw=2,
            label=f"variante {vazao} kg/s")
    ax.plot(*HATAMI["fig09"][f"D_{vazao}"], "--", color=CORES[vazao], lw=1.5, label=f"artigo {vazao} kg/s")

ax.set_xlim(0, 600)
ax.set_ylim(bottom=0)
ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
acabamento(ax, "Tempo de secagem (min)", "D (m²/s)", "Evolução do Coeficiente de Difusão (Fig. 9)")
plt.tight_layout()
plt.show()

"""## 4.9 Fig. 10 — Razão de umidade

MR da umidade média da fatia (Eq. 34). O M_e = 0,23 do artigo só define a escala de MR: o equilíbrio do modelo vem da isoterma de Henderson e do ar, então MR pode ficar levemente negativo no fim.
"""

fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(14, 6))

exp_10 = []
mod_10 = []
var_10 = []

for vazao in VAZOES:
    V = VELOCIDADES[vazao]
    t_exp, MR_exp = HATAMI["fig10a"][f"exp_{V}"]

    MR = razao_umidade(res[vazao])
    MR_var = razao_umidade(res_var[vazao])
    t_mod = tempo_min(res[vazao])

    ax_a.plot(t_mod, MR, "-", color=CORES[vazao], lw=2, label=f"modelo geral {V} m/s")
#    ax_a.plot(t_mod, MR_var, ":", color=CORES[vazao], lw=2)
    ax_a.plot(*HATAMI["fig10a"][f"modelo_{V}"], "--", color=CORES[vazao], lw=1.5)
    ax_a.plot(t_exp, MR_exp, "o", color=CORES[vazao], ms=4)

    exp_10.extend(MR_exp)
    mod_10.extend(np.interp(t_exp, t_mod, MR))
    var_10.extend(np.interp(t_exp, t_mod, MR_var))

ax_a.set_xlim(0, 600)
ax_a.set_ylim(-0.05, 1.05)
acabamento(ax_a, "Tempo (min)", "Razão de umidade", "Evolução da Razão de Umidade (Fig. 10a)")

dispersao(ax_b, {"modelo geral": (exp_10, mod_10, "D"), "variante": (exp_10, var_10, "x")}, "Ajuste do Modelo vs Dados Experimentais (Fig. 10b)")

plt.tight_layout()
plt.show()

"""## 4.10 Fig. 11 — Umidade ao longo da espessura

O artigo não informa as posições X1 e X2. Aqui (0,016 kg/s): X = 0 no plano central da fatia, X1 = b/2 e X2 = superfície exposta (b = 1,3 mm).
"""

nb = CFG["nb"]

POSICOES = {
    "X0": (0, "X = 0", "tab:blue"),
    "X1": (nb // 2, "X1 = b/2", "tab:red"),
    "X2": (nb - 1, "X2 = b", "tab:green"),
}

fig, ax = plt.subplots(figsize=(8, 5))

for chave, (no, rotulo, cor) in POSICOES.items():
    ax.plot(tempo_min(R), R["U"][:, no], "-", color=cor, lw=2, label=f"modelo geral, {rotulo}")
    ax.plot(tempo_min(res_var[0.016]), res_var[0.016]["U"][:, no], ":", color=cor, lw=2)
    ax.plot(*HATAMI["fig11"][chave], "--", color=cor, lw=1.5, label=f"artigo, {chave}")

ax.set_xlim(0, 600)
ax.set_ylim(0, 4)
acabamento(ax, "Tempo de secagem (min)", "Umidade (kg/kg b.s.)", "Conteúdo de material úmido pelo tempo\n [Fig. 11 (pontilhado: variante D Fig. 9)]")
plt.tight_layout()
plt.show()

"""## 4.11 Fig. 12 — Taxa de secagem × razão de umidade

−dM̄/dt em kg de água por kg de sólido seco **por minuto** (a unidade que torna o eixo do artigo compatível com a Fig. 10a).
"""

fig, ax = plt.subplots(figsize=(8, 5))

for vazao in VAZOES:
    for Rk, estilo, nome in ((res[vazao], "-", "modelo geral"), (res_var[vazao], ":", "variante")):
        taxa = -np.gradient(umidade_media(Rk), tempo_min(Rk))
        ax.plot(razao_umidade(Rk), taxa, estilo, color=CORES[vazao], lw=2, label=f"{nome} {vazao} kg/s")

    ax.plot(*HATAMI["fig12"][f"{vazao}"], "--", color=CORES[vazao], lw=1.5, label=f"artigo {vazao} kg/s")

ax.set_xlim(0, 1)
ax.set_ylim(bottom=0)
acabamento(ax, "Razão de umidade", "Taxa de secagem (g/g b.s. por min)", "Variação da taxa de secagem com a quantidade de conteúdo úmido (Fig. 12)")
plt.tight_layout()
plt.show()

"""## 4.12 Fig. 13 — Energia recebida pelo ar e radiação incidente

Energias integradas em intervalos de 15 min, das 9 h às 17 h.
* Ar: Q_a = ∫ ṁ·c_a·(T_saída − T_entrada) dt (eixo esquerdo).
* Radiação: Q_rad = ∫ I_t·L·b dt sobre a área do coletor (eixo direito, 4,5 × o esquerdo, como no artigo).

O coletor parte de T_am às 9 h (Eq. 16), por isso Q_a começa perto de zero; a Fig. 13 do artigo corresponde a um coletor já aquecido às 9 h.
"""

INTERVALO = 15 * 60
limites = np.arange(9 * 3600, 17 * 3600 + 1, INTERVALO)
centros = (limites[:-1] + limites[1:]) / 2 / 3600


def energia_por_intervalo(t, potencia):
    """Integra a potência (W) em cada intervalo de 15 min; resultado em kJ."""
    energias = []
    for inicio, fim in zip(limites[:-1], limites[1:]):
        dentro = (t >= inicio) & (t <= fim)
        energias.append(np.trapezoid(potencia[dentro], t[dentro]) / 1e3)
    return np.array(energias)


fig, ax = plt.subplots(figsize=(8, 5))
ax_dir = ax.twinx()

for vazao in VAZOES:
    Rk = res[vazao]
    potencia_ar = vazao * Rk["coef"]["c_a"] * (Rk["Ta"][:, 1] - Rk["Ta"][:, 0])
    Q_ar = energia_por_intervalo(Rk["t"], potencia_ar)

    ax.plot(centros, Q_ar, "-", color=CORES[vazao], lw=2, label=f"modelo geral {vazao} kg/s")
    ax.plot(*HATAMI["fig13"][f"Qa_{vazao}"], "--", color=CORES[vazao], lw=1.5, label=f"artigo {vazao} kg/s")

potencia_rad = R["I"] * CFG["L"] * CFG["b_col"]
Q_rad = energia_por_intervalo(R["t"], potencia_rad)

horas_rad, Q_rad_esq = HATAMI["fig13"]["Qrad_esq"]

ax_dir.plot(centros, Q_rad, "-", color="indigo", lw=2.5, label="modelo geral, Q_rad")
ax_dir.plot(horas_rad, 4.5 * np.array(Q_rad_esq), "--", color="indigo", lw=1.5, label="artigo, Q_rad")

topo = max(ax.get_ylim()[1], ax_dir.get_ylim()[1] / 4.5)

ax.set_xlim(8, 18)
ax.set_ylim(0, topo)
ax_dir.set_ylim(0, 4.5 * topo)
ax_dir.set_ylabel("Energia recebida pelo coletor (kJ)")
ax_dir.legend(fontsize=8, loc="upper right")
acabamento(ax, "Hora", "Energia recebida pelo ar (kJ)", "Variação da Energia Recebida pelo ar e pelo coletor (Fig. 13)")
ax.legend(fontsize=8, loc="upper left")
plt.tight_layout()
plt.show()

"""## 4.13 Resumo das três vazões

Erros contra os pontos experimentais do artigo (RMS) e indicadores de secagem.
"""

def rms(erros):
    return np.sqrt(np.mean(np.square(erros)))


linhas = {}

for nome, conjunto in (("modelo geral", res), ("variante D Fig. 9", res_var)):
    for vazao in VAZOES:
        Rk = conjunto[vazao]
        V = VELOCIDADES[vazao]
        t_mod = tempo_min(Rk)
        mr = razao_umidade(Rk)
        perdida, evaporada, erro_massa = balanco_massa(Rk)

        t_exp, T_exp = HATAMI["fig06a"][f"exp_{vazao}"]
        erro_ar_saida = np.interp(t_exp, Rk["t"] / 3600, Rk["Ta"][:, 1] - 273.15) - np.array(T_exp)

        t_exp, T_exp = HATAMI["fig08a"][f"exp_{V}"]
        erro_ar_camara = np.interp(t_exp, t_mod, Rk["Ta"][:, 1] - 273.15) - np.array(T_exp)

        t_exp, MR_exp = HATAMI["fig10a"][f"exp_{V}"]
        erro_MR = np.interp(t_exp, t_mod, mr) - np.array(MR_exp)

        linhas[(nome, vazao)] = {
            "T ar saída máx (°C)": Rk["Ta"][:, 1].max() - 273.15,
            "erro RMS ar × Fig. 6a (°C)": rms(erro_ar_saida),
            "erro RMS ar × Fig. 8a (°C)": rms(erro_ar_camara),
            "T_m mín (°C)": Rk["Tm"][:, -1].min() - 273.15,
            "T_m máx (°C)": Rk["Tm"][:, -1].max() - 273.15,
            "MR aos 200 min": np.interp(200, t_mod, mr),
            "erro RMS MR × Fig. 10a": rms(erro_MR),
            "tempo até MR = 0,1 (min)": tempo_ate(Rk, 0.1),
            "M às 16 h": valor_as(Rk, 16, umidade_media(Rk)),
            "erro balanço massa (%)": erro_massa,
        }

resumo = pd.DataFrame(linhas).T
resumo.index.names = ["modelo", "ṁ (kg/s)"]
resumo

tempos_exp = {}

for vazao in VAZOES:
    t_exp, MR_exp = HATAMI["fig10a"][f"exp_{VELOCIDADES[vazao]}"]
    tempos_exp[vazao] = np.interp(0.1, np.array(MR_exp)[::-1], np.array(t_exp)[::-1])

print("Tempo até MR = 0,1 no experimento (min):", {v: round(t) for v, t in tempos_exp.items()})

"""**Leitura:**
* **Ar:** com o coletor `'fisico'`, vento de 4 m/s e placa de 2 cm, o ar sai a no máximo ~62 °C na menor vazão, como na Fig. 6a. O erro RMS fica entre 1,4 e 3,5 K contra a saída do coletor (Fig. 6a) e entre 2,2 e 4,6 K contra o ar da câmara (Fig. 8a). O maior desvio é a 1 m/s contra a Fig. 8a: o ar medido na câmara fica até ~5–6 K acima do ar do modelo à tarde.
* **Umidade (Fig. 10a):** com a fatia de 2,6 mm secando pelas duas faces e o D de K&H, o modelo acompanha a MR medida nas três vazões, com erro RMS de 0,03–0,05 e a mesma ordem entre vazões do experimento: MR = 0,1 em 173 / 224 / 260 min, contra 142 / 180 / 224 min. Na Fig. 10b, R² = 0,977, igual ao publicado pelo artigo.
* **Variante D da Fig. 9:** com a fatia fina, seca rápido demais (MR = 0,1 em 100–132 min) e inverte a ordem entre vazões.
* **Temperatura da fatia:** a superfície passa a primeira hora perto do bulbo úmido (~23 °C) e depois sobe em direção ao ar. Não há medida para comparar: o experimento só mediu o ar.
* **Fig. 12:** a taxa de secagem tem um pico inicial, um patamar e depois cai, o formato clássico.
* **Fig. 13:** o coletor parte frio às 9 h (Eq. 16), por isso Q_a começa perto de zero.

# 5. Peso de cada correção ("tira uma por vez")

Partindo do modelo geral (0,016 kg/s), cada linha desfaz **uma** correção; a última desfaz todas (≈ material da v2).
"""

DESFAZ = {
    "modelo geral (todas as correções)": {},
    "F1 desfeita: estoque com ρ_d": dict(INVENTARIO="rho_d"),
    "F2 desfeita: uma face (b = 2,6 mm)": dict(b_mat=2.6e-3, nb=7),
    "F3 desfeita: L = 2 m": dict(L_mat=2.0),
    "F4 desfeita: isoterma linear": dict(ISOTERMA="linear"),
    "D desfeita: Eq. 23 na T do material": dict(D="eq23", D_TEMP="material"),
    "todas desfeitas (≈ v2)": dict(INVENTARIO="rho_d", b_mat=2.6e-3, nb=7, L_mat=2.0,
                                   ISOTERMA="linear", D="eq23", D_TEMP="material"),
}

linhas = {}

for nome, mudanca in DESFAZ.items():
    Rk = simular(CFG, tn=16 * 3600, **mudanca)
    mr = razao_umidade(Rk)
    completa = Rk["situacao"] == "ok"

    if completa:
        M_final = umidade_media(Rk)[-1]
    else:
        M_final = np.nan

    linhas[nome] = {
        "MR aos 200 min": np.interp(200, tempo_min(Rk), mr),
        "M às 16 h": M_final,
        "T_m mín (°C)": Rk["Tm"][:, -1].min() - 273.15,
        "situação": Rk["situacao"],
    }

pd.DataFrame(linhas).T

"""**Leitura:**
* **F1, F2 e F3:** cada uma, desfeita sozinha, atrasa a secagem: MR aos 200 min sobe de 0,05 para 0,41–0,64, e M às 16 h de 0,19 para 0,34–0,61. Desfeitas todas, como na v2, a fatia praticamente não seca (M = 3,15 às 16 h).
* **F4:** a isoterma linear não tem equilíbrio físico quando a superfície fica mais quente que o ar ambiente; ela leva a umidade da superfície a valores negativos e a simulação é interrompida (às 11,7 h).
* **Eq. 23 na temperatura do material:** dá um D bem maior que o medido por K&H; com a fatia fina, a secagem fica mais rápida que a do experimento (MR ≈ 0 aos 200 min).

# 6. Sensibilidade a duas escolhas em aberto

* **Coletor**: o modelo usa o modo `'fisico'` (placa ↔ vidro ↔ céu), com vento de 4 m/s na Eq. 19 e placa de 2 cm. A alternativa é o coletor da v2: a placa troca radiação com o céu **e** com o vidro (como na Eq. 12 do artigo), Re do duto na Eq. 19 e placa de 2 mm.
* **Espessura**: 2,6 mm com uma face exposta (b = 2,6 mm) em vez de duas.
* **Difusividade**: a variante da Fig. 9 já aparece na Seção 4; aqui entra também a Eq. 23 impressa.
"""

CASOS = {
    "modelo geral (referência)": {},
    "coletor da v2": dict(COLETOR="v2", V_VENTO=None, l_p=0.002),
    "uma face, b = 2,6 mm": dict(b_mat=2.6e-3, nb=7),
    "variante D da Fig. 9": VARIANTE_D,
    "D da Eq. 23 (T do material)": dict(D="eq23", D_TEMP="material"),
}

linhas = {}

for nome, mudanca in CASOS.items():
    for vazao in VAZOES:
        Rk = simular(CFG, m_dot=vazao, tn=16 * 3600, **mudanca)
        mr = razao_umidade(Rk)
        linhas[(nome, vazao)] = {
            "T ar saída máx (°C)": Rk["Ta"][:, 1].max() - 273.15,
            "MR aos 200 min": np.interp(200, tempo_min(Rk), mr),
            "M às 16 h": umidade_media(Rk)[-1],
        }

sensibilidade = pd.DataFrame(linhas).T
sensibilidade.index.names = ["caso", "ṁ (kg/s)"]
sensibilidade

"""**Leitura:**
* **Coletor da v2:** o ar sai ~10 K mais frio na menor vazão (52 °C contra 62 °C), fora da Fig. 6a. Com a fatia fina, a secagem muda pouco (M às 16 h: 0,24 / 0,31 / 0,35, contra 0,19 / 0,26 / 0,32).
* **Uma face exposta:** a espessura que a água precisa atravessar dobra, e a secagem fica muito mais lenta (MR aos 200 min de 0,41–0,55, contra 0,05–0,17).
* **Variante D da Fig. 9 e Eq. 23:** as duas usam a temperatura do material e dão D maiores que o de K&H; com a fatia fina, a fatia chega ao equilíbrio antes dos 200 min nas três vazões, e a diferença entre vazões desaparece. Com o D de K&H (na temperatura do ar), a secagem depende da vazão, como no experimento.

# 7. Conclusões

* **Um só modelo, que conserva energia, reproduz os dois conjuntos de experimentos:** os de K&H (erro de ~8 % na Tabela 3) e os de Hatami (ar na saída do coletor e na câmara com erro RMS de 1,4–4,6 K; MR com erro RMS de 0,03–0,05 e R² = 0,977 na Fig. 10b).
* **O que fechou a comparação com Hatami** foi usar a espessura medida (2,6 mm, Hatami et al., 2017) e comparar a Fig. 8a com o ar da câmara, que é o que os termopares mediram. Nenhuma calibração do material foi feita contra os dados de Hatami: o material e a difusividade vêm de K&H.
* **Variante D da Fig. 9:** com a fatia fina, seca rápido demais e apaga a dependência com a vazão.
* **A temperatura real da fatia não foi medida** em nenhum dos dois artigos de Hatami; o modelo prevê ~23 °C (bulbo úmido) na primeira hora e aquecimento em direção ao ar depois.

**Hipóteses que permanecem:**
* fatia de 2,6 mm com as duas faces expostas (bandejas de tela; o artigo não informa o tipo de bandeja);
* M₀ = 3,5 do Apêndice A (Hatami et al., 2017, citam ~3,0);
* umidade do ar ambiente, φ = 0,40;
* emissividade do vidro, ε_g = 0,9;
* área da câmara, A_cam = 0,0375 m²;
* ar da câmara igual ao que sai do coletor, sem perdas nem recirculação;
* o ar do coletor não recebe o vapor do material (acoplamento de mão única);
* coletor parte de T_am às 9 h (Eq. 16);
* M_e = 0,23 só define MR; o equilíbrio vem da isoterma de Henderson e do ar.

**Escolhas em aberto** (Seção 6): o modelo radiativo do coletor, o número de faces expostas da fatia e a difusividade.
"""