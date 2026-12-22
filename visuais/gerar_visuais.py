"""
Gera todos os visuais animados do meu README de perfil.

Cada imagem é um SVG escrito na mão pelo Python: nada de GIF ou template.
O gráfico "Um modelo aprendendo" treina um Gradient Boosting de verdade e
desenha o que ele aprendeu a cada árvore.

Como rodar:
    pip install numpy scikit-learn fonttools
    python gerar_visuais.py
"""

import math
import random
import re
import urllib.request
from pathlib import Path

import numpy as np
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.ttLib import TTFont
from sklearn.datasets import make_moons
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import log_loss

PASTA = Path(__file__).parent

# ---------------------------------------------------------------- cores
# As mesmas da capa do meu LinkedIn
FUNDO = "#0d1f16"
VERDE_ESCURO = "#1c4a26"
LINHA = "#2b4a33"
GALHO = "#6fae54"
FOLHA = "#b9f58d"
LIMAO = "#b5ff3d"
BRANCO = "#f4f7f0"
SUAVE = "#a9c7a2"


# ---------------------------------------------------------------- textos
# O GitHub não carrega fontes externas dentro de um SVG. A saída foi
# transformar cada letra em desenho: assim fica igual em qualquer lugar.
def carregar_fontes():
    pasta = PASTA / ".fontes"
    pasta.mkdir(exist_ok=True)
    css = None
    fontes = {}
    for peso in (400, 700, 800):
        arquivo = pasta / f"jetbrains-mono-{peso}.ttf"
        if not arquivo.exists():
            if css is None:
                url = "https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700;800"
                css = urllib.request.urlopen(url).read().decode()
            link = re.search(rf"font-weight: {peso};.*?url\((.*?\.ttf)\)", css, re.S).group(1)
            arquivo.write_bytes(urllib.request.urlopen(link).read())
        fontes[peso] = TTFont(arquivo)
    return fontes


FONTES = carregar_fontes()


def n(valor):
    """Número curtinho, para o arquivo não ficar gigante."""
    return f"{valor:.2f}".rstrip("0").rstrip(".")


class Imagem:
    """Uma folha em branco que vai juntando pedaços de SVG."""

    def __init__(self, largura, altura, titulo):
        self.largura, self.altura, self.titulo = largura, altura, titulo
        self.partes, self.css, self.letras = [], [], {}

    def add(self, svg):
        self.partes.append(svg)

    def texto(self, x, y, frase, tamanho=14, peso=400, cor=BRANCO, ancora="inicio", extra=""):
        fonte = FONTES[peso]
        mapa, glifos = fonte.getBestCmap(), fonte.getGlyphSet()
        escala = tamanho / fonte["head"].unitsPerEm
        passo = glifos["a"].width
        total = passo * len(frase) * escala
        x -= {"inicio": 0, "meio": total / 2, "fim": total}[ancora]
        usos = []
        for i, letra in enumerate(frase):
            if letra == " ":
                continue
            codigo = f"l{peso}{ord(letra)}"
            if codigo not in self.letras:
                caneta = SVGPathPen(glifos, ntos=lambda v: str(round(v)))
                glifos[mapa[ord(letra)]].draw(caneta)
                self.letras[codigo] = caneta.getCommands()
            usos.append(f'<use href="#{codigo}" x="{i * passo}"/>')
        self.add(
            f'<g {extra}><g fill="{cor}" transform="translate({n(x)} {n(y)}) '
            f'scale({escala:.5f} {-escala:.5f})">{"".join(usos)}</g></g>'
        )

    def janela(self, nome, inicio, fim, duracao, parado=False):
        """Classe CSS que só aparece entre `inicio` e `fim` (em segundos)."""
        a, b = 100 * inicio / duracao, 100 * fim / duracao
        quadros = []
        if a > 0:
            quadros.append(f"0%,{a:.2f}%{{opacity:0}}")
        quadros.append(f"{a + (0.01 if a > 0 else 0):.2f}%,{min(b, 100):.2f}%{{opacity:1}}")
        if b < 100:
            quadros.append(f"{b + 0.01:.2f}%,100%{{opacity:0}}")
        self.css.append(f"@keyframes {nome}{{{''.join(quadros)}}}")
        self.css.append(f".{nome}{{opacity:{int(parado)};animation:{nome} {duracao}s infinite}}")

    def fundo(self, raio=14, brilho=(0.1, 0.5)):
        self.add(
            f'<defs><radialGradient id="f" cx="{brilho[0]}" cy="{brilho[1]}" r=".75">'
            f'<stop offset="0" stop-color="{VERDE_ESCURO}"/><stop offset="1" stop-color="{FUNDO}"/>'
            f'</radialGradient></defs><rect width="{self.largura}" height="{self.altura}" rx="{raio}" fill="url(#f)"/>'
        )

    def salvar(self, nome):
        letras = "".join(f'<path id="{k}" d="{d}"/>' for k, d in self.letras.items())
        # Quem prefere menos movimento no sistema vê tudo parado
        css = "".join(self.css) + "@media(prefers-reduced-motion:reduce){*{animation:none!important}}"
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.largura} {self.altura}" '
            f'width="{self.largura}" height="{self.altura}" role="img"><title>{self.titulo}</title>'
            f"<style>{css}</style><defs>{letras}</defs>{''.join(self.partes)}</svg>"
        )
        (PASTA / nome).write_text(svg, encoding="utf-8")
        print(f"{nome:<28} {len(svg) / 1024:6.1f} KB")


# ---------------------------------------------------------------- 1. capa
# A árvore de decisão da minha capa do LinkedIn. A cada volta, um "dado"
# desce por um caminho diferente e chega em uma das minhas áreas.
NOS = {
    "R": (70, 150), "A": (140, 85), "B": (140, 215),
    "A1": (215, 48), "A2": (215, 118), "B1": (215, 182), "B2": (215, 252),
    "a": (290, 30), "b": (290, 62), "c": (290, 100), "d": (290, 134),
    "e": (290, 166), "f": (290, 198), "g": (290, 236), "h": (290, 268),
    "b1": (360, 50), "b2": (360, 72), "c1": (360, 92), "c2": (360, 112),
    "f1": (360, 186), "f2": (360, 208), "g1": (360, 226), "g2": (360, 246),
}
FILHOS = {
    "R": "A B", "A": "A1 A2", "B": "B1 B2", "A1": "a b", "A2": "c d",
    "B1": "e f", "B2": "g h", "b": "b1 b2", "c": "c1 c2", "f": "f1 f2", "g": "g1 g2",
}
CAMINHOS = [
    ("Data Science", ["R", "A", "A2", "c", "c2"]),
    ("Machine Learning", ["R", "B", "B1", "f", "f1"]),
    ("IA & LLMs", ["R", "A", "A1", "b", "b2"]),
]


def capa(celular=False):
    img = Imagem(420, 430, "Rafael Pereira") if celular else Imagem(860, 300, "Rafael Pereira")
    img.fundo(brilho=(0.5, 0.2) if celular else (0.12, 0.5))

    if celular:  # no celular a árvore cresce de cima para baixo
        ponto = lambda p: (45 + (p[1] - 30) * 1.39, 38 + (p[0] - 70) * 0.62)
        chegada, inicio = (210, 268), (210, 0)
    else:
        ponto = lambda p: p
        chegada, inicio = (424, 169), (0, 175)
    pos = {k: ponto(v) for k, v in NOS.items()}

    def curva(p, q):
        (x1, y1), (x2, y2) = p, q
        if celular:
            m = (y1 + y2) / 2
            return f"C{n(x1)} {n(m)} {n(x2)} {n(m)} {n(x2)} {n(y2)}"
        m = (x1 + x2) / 2
        return f"C{n(m)} {n(y1)} {n(m)} {n(y2)} {n(x2)} {n(y2)}"

    galhos = f"M{inicio[0]} {inicio[1]}" + curva(inicio, pos["R"])
    for pai, filhos in FILHOS.items():
        for filho in filhos.split():
            galhos += f"M{n(pos[pai][0])} {n(pos[pai][1])}" + curva(pos[pai], pos[filho])
    img.add(f'<path d="{galhos}" fill="none" stroke="{GALHO}" stroke-width="2" opacity=".6"/>')
    for nome, (x, y) in pos.items():
        if nome in FILHOS:
            img.add(f'<circle cx="{n(x)}" cy="{n(y)}" r="4" fill="{FUNDO}" stroke="{GALHO}" stroke-width="2"/>')
        else:
            img.add(f'<circle cx="{n(x)}" cy="{n(y)}" r="4" fill="{GALHO}"/>')

    # Cada caminho dura 4 s; os três formam uma volta de 12 s
    total, vez = 12, 4
    img.css.append(
        f"@keyframes anda{{0%{{stroke-dashoffset:1;opacity:1}}11%{{stroke-dashoffset:0}}"
        f"31%{{stroke-dashoffset:0;opacity:1}}33.3%,100%{{stroke-dashoffset:0;opacity:0}}}}"
        f"@keyframes chega{{0%,8%{{opacity:0;transform:translateX(-10px)}}12%,31%{{opacity:1;transform:none}}"
        f"33.3%,100%{{opacity:0;transform:none}}}}"
    )
    for i, (area, caminho) in enumerate(CAMINHOS):
        d, atual = f"M{inicio[0]} {inicio[1]}", inicio
        for no in caminho:
            d += curva(atual, pos[no])
            atual = pos[no]
        d += curva(atual, chegada)
        parado = 1 if i == 0 else 0
        img.css.append(
            f".p{i}{{stroke-dasharray:1;opacity:{parado};animation:anda {total}s {i * vez}s infinite backwards}}"
            f".t{i}{{opacity:{parado};animation:chega {total}s {i * vez}s infinite backwards}}"
        )
        # `backwards` mostraria o começo do caminho antes da hora, então
        # quem ainda não entrou fica escondido por fora
        img.css.append(f"@keyframes e{i}{{from{{opacity:0}}to{{opacity:0}}}}.e{i}{{animation:e{i} {i * vez}s}}")
        img.add(f'<g class="e{i}" fill="none" stroke="{LIMAO}" stroke-linecap="round">')
        for grossura, opacidade in ((12, 0.12), (7, 0.2), (3, 1)):
            img.add(f'<g opacity="{opacidade}"><path class="p{i}" pathLength="1" d="{d}" stroke-width="{grossura}"/></g>')
        for j, no in enumerate(caminho):
            x, y = pos[no]
            quando = 1.5 + j * 1.9  # acende na hora em que a linha passa por ele
            img.css.append(
                f"@keyframes n{i}{j}{{0%,{n(quando)}%{{opacity:0}}{n(quando + 1)}%,31%{{opacity:1}}33.3%,100%{{opacity:0}}}}"
                f".n{i}{j}{{opacity:{parado};animation:n{i}{j} {total}s {i * vez}s infinite backwards}}"
            )
            img.add(f'<circle class="n{i}{j}" cx="{n(x)}" cy="{n(y)}" r="5" fill="{FUNDO}" stroke-width="3"/>')
        cx, cy = chegada
        seta = f"M{cx - 7} {cy - 8}L{cx} {cy + 1}L{cx + 7} {cy - 8}" if celular else f"M{cx - 8} {cy - 7}L{cx + 1} {cy}L{cx - 8} {cy + 7}"
        img.add(f'<path class="t{i}" d="{seta}" stroke-width="3" stroke-linejoin="round"/></g>')
        if celular:
            img.texto(210, 350, area, 26, 800, LIMAO, "meio", f'class="t{i}"')
        else:
            img.texto(442, 179, area, 30, 800, LIMAO, extra=f'class="t{i}"')

    if celular:
        img.texto(210, 312, "Rafael Pereira", 40, 800, BRANCO, "meio")
        img.texto(210, 384, "Sistemas de Informação, UFF", 16, 400, BRANCO, "meio")
        img.texto(210, 408, "Niterói, Rio de Janeiro", 16, 400, FOLHA, "meio")
    else:
        img.texto(440, 128, "Rafael Pereira", 46, 800)
        img.texto(442, 222, "Sistemas de Informação, UFF", 15)
        img.texto(442, 246, "Niterói, Rio de Janeiro", 15, cor=FOLHA)
    img.salvar("capa-celular.svg" if celular else "capa.svg")


# ---------------------------------------------------------------- 2. modelo
# Um Gradient Boosting aprendendo a separar dois grupos de pontos.
ARVORES = [1, 2, 3, 4, 6, 8, 11, 15, 20, 27, 36, 48, 64, 85, 113, 150, 200]
MALHA = (78, 56)  # colunas e linhas do mapa de decisão


def treinar():
    x, y = make_moons(n_samples=600, noise=0.3, random_state=7)
    x_treino, y_treino, x_val, y_val = x[:240], y[:240], x[240:], y[240:]
    modelo = GradientBoostingClassifier(
        n_estimators=ARVORES[-1], learning_rate=0.12, max_depth=3, random_state=7
    ).fit(x_treino, y_treino)

    erro_treino = [log_loss(y_treino, p) for p in modelo.staged_predict_proba(x_treino)]
    erro_val = [log_loss(y_val, p) for p in modelo.staged_predict_proba(x_val)]

    limites = (x[:, 0].min() - 0.2, x[:, 0].max() + 0.2, x[:, 1].min() - 0.2, x[:, 1].max() + 0.2)
    gx = np.linspace(limites[0], limites[1], MALHA[0])
    gy = np.linspace(limites[3], limites[2], MALHA[1])
    grade = np.array([[a, b] for b in gy for a in gx])
    mapas = [p[:, 1].reshape(MALHA[1], MALHA[0]) for p in modelo.staged_predict_proba(grade)]
    return x_treino, y_treino, erro_treino, erro_val, mapas, limites


def mapa_para_path(mascara, larg, alt):
    """Junta as células vizinhas de cada linha e devolve um único path."""
    d = ""
    for j, linha in enumerate(mascara):
        i = 0
        while i < len(linha):
            if linha[i]:
                k = i
                while k < len(linha) and linha[k]:
                    k += 1
                d += f"M{n(i * larg)} {n(j * alt)}h{n((k - i) * larg)}v{n(alt)}h{n((i - k) * larg)}z"
                i = k
            i += 1
    return d


def modelo_aprendendo(dados, celular=False):
    x, y, erro_treino, erro_val, mapas, lim = dados
    melhor = int(np.argmin(erro_val)) + 1  # quantas árvores deram o menor erro
    passos = sorted(set(ARVORES + [melhor]))

    if celular:
        img = Imagem(420, 740, "Um modelo aprendendo")
        mx, my, ml, ma = 24, 112, 372, 268
        cx, cy, cl, ca = 62, 490, 330, 170
    else:
        img = Imagem(860, 420, "Um modelo aprendendo")
        mx, my, ml, ma = 28, 92, 400, 288
        cx, cy, cl, ca = 500, 160, 326, 186
    img.fundo(brilho=(0.9, 0.1))

    # Linha do tempo: cada passo dura 0,5 s, com pausas no melhor e no fim
    tempos, t = [], 0
    for p in passos:
        dura = 2.4 if p in (melhor, passos[-1]) else 0.5
        tempos.append((t, t + dura))
        t += dura
    total = n(t)
    for i, (a, b) in enumerate(tempos):
        img.janela(f"q{i}", a, b, float(total), parado=passos[i] == melhor)

    img.texto(mx, 44, "Um modelo aprendendo", 22 if celular else 24, 800)
    img.texto(mx, 70, "Gradient Boosting, dados sintéticos", 15, cor=SUAVE)

    # Mapa de decisão
    img.add(f'<clipPath id="c"><rect x="{mx}" y="{my}" width="{ml}" height="{ma}" rx="8"/></clipPath>')
    img.add(f'<g clip-path="url(#c)"><rect x="{mx}" y="{my}" width="{ml}" height="{ma}" fill="#0a1811"/>')
    larg, alt = ml / MALHA[0], ma / MALHA[1]
    for i, p in enumerate(passos):
        mapa = mapas[p - 1]
        camadas = "".join(
            f'<path d="{mapa_para_path(mapa > corte, larg, alt)}"/>' for corte in (0.35, 0.5, 0.65, 0.85)
        )
        img.add(f'<g class="q{i}"><g transform="translate({mx} {my})" fill="{GALHO}" fill-opacity=".2" shape-rendering="crispEdges">{camadas}</g></g>')
    for (a, b), classe in zip(x, y):
        px = mx + (a - lim[0]) / (lim[1] - lim[0]) * ml
        py = my + (lim[3] - b) / (lim[3] - lim[2]) * ma
        if classe:
            img.add(f'<circle cx="{n(px)}" cy="{n(py)}" r="4" fill="{LIMAO}" stroke="{FUNDO}"/>')
        else:
            img.add(f'<circle cx="{n(px)}" cy="{n(py)}" r="3.4" fill="{FUNDO}" stroke="{BRANCO}" stroke-width="1.6"/>')
    img.add("</g>")

    # Contador de árvores
    topo = cy - 68
    for i, p in enumerate(passos):
        img.texto(cx - 38, topo + 22, str(p), 40, 800, LIMAO, extra=f'class="q{i}"')
        dx = 24 * len(str(p)) + 10
        img.texto(cx - 38 + dx, topo + 22, "árvore" if p == 1 else "árvores", 16, extra=f'class="q{i}"')

    # Curva de erro (o eixo x é logarítmico: o começo muda muito mais rápido)
    teto = 0.7
    fx = lambda k: cx + math.log(k) / math.log(ARVORES[-1]) * cl
    fy = lambda e: cy + ca - min(e, teto) / teto * ca
    for e in (0, 0.2, 0.4, 0.6):
        img.add(f'<path d="M{cx} {n(fy(e))}h{cl}" stroke="{LINHA}"/>')
        img.texto(cx - 10, fy(e) + 4.5, f"{e:.1f}".replace(".", ","), 13, cor=SUAVE, ancora="fim")
    for k in (1, 10, 50, 200):
        img.texto(fx(k), cy + ca + 22, str(k), 13, cor=SUAVE, ancora="meio")
    img.texto(cx + cl / 2, cy + ca + 44, "erro (log loss) por número de árvores", 13, cor=SUAVE, ancora="meio")

    def linha(erros):
        return "M" + "L".join(f"{n(fx(k + 1))} {n(fy(e))}" for k, e in enumerate(erros))

    img.add(f'<path d="{linha(erro_treino)}" fill="none" stroke="{SUAVE}" stroke-width="2" stroke-linejoin="round"/>')
    img.add(f'<path d="{linha(erro_val)}" fill="none" stroke="{LIMAO}" stroke-width="2.5" stroke-linejoin="round"/>')
    img.texto(fx(200), fy(erro_val[-1]) - 12, "validação", 14, 700, ancora="fim")
    img.texto(fx(17), fy(erro_treino[16]) + 18, "treino", 14, 700, ancora="fim")

    # Melhor ponto: depois daqui o modelo só decora
    bx, by = fx(melhor), fy(erro_val[melhor - 1])
    img.add(f'<path d="M{n(bx)} {n(by - 12)}V{n(cy + 14)}" stroke="{BRANCO}"/>')
    img.texto(bx, cy + 4, f"melhor ponto: {melhor}", 14, 700, ancora="meio")

    # Bolinhas que andam nas duas curvas
    for nome, erros, cor in (("bt", erro_treino, SUAVE), ("bv", erro_val, LIMAO)):
        quadros = "".join(
            f"{100 * a / float(total):.2f}%,{100 * (b - 0.2) / float(total):.2f}%"
            f"{{transform:translate({n(fx(p))}px,{n(fy(erros[p - 1]))}px)}}"
            for p, (a, b) in zip(passos, tempos)
        )
        img.css.append(
            f"@keyframes {nome}{{{quadros}}}.{nome}{{transform:translate({n(bx)}px,{n(fy(erros[melhor - 1]))}px);"
            f"animation:{nome} {total}s infinite}}"
        )
        img.add(f'<circle class="{nome}" r="6" fill="{cor}" stroke="{FUNDO}" stroke-width="2"/>')
    print(f"  melhor: {melhor} árvores | val {erro_val[melhor - 1]:.3f} -> {erro_val[-1]:.3f} | treino final {erro_treino[-1]:.3f}")
    img.salvar("modelo-celular.svg" if celular else "modelo.svg")


# ---------------------------------------------------------------- 3. competição
def competicao(celular=False):
    posicao, participantes = 579, 9001
    if celular:
        img, colunas, linhas, passo, ox, oy = Imagem(420, 616, "GCI World 2026"), 30, 30, 12.2, 33, 218
    else:
        img, colunas, linhas, passo, ox, oy = Imagem(860, 300, "GCI World 2026"), 45, 20, 10.2, 382, 42
    img.fundo(brilho=(0.45 if not celular else 0.1, 0.3))

    img.texto(28, 50, "GCI World 2026", 16, 700, FOLHA)
    img.texto(26, 112 if not celular else 108, "Top 6,4%", 60, 800, LIMAO)
    if celular:
        img.texto(28, 142, "579º lugar entre 9.001 participantes", 16)
        img.texto(28, 168, "Home Credit, adaptada do Kaggle (2018)", 15, cor=SUAVE)
        img.texto(28, 190, "Resultado provisório", 15, cor=SUAVE)
    else:
        img.texto(28, 152, "579º lugar entre", 18)
        img.texto(28, 176, "9.001 participantes", 18)
        img.texto(28, 214, "Home Credit Default Risk,", 15, cor=SUAVE)
        img.texto(28, 236, "adaptada do Kaggle (2018)", 15, cor=SUAVE)
        img.texto(28, 258, "Resultado provisório", 15, cor=SUAVE)

    # Cada ponto são 10 pessoas. Os acesos: do 1º lugar até mim
    meu_ponto = math.ceil(posicao / 10) - 1
    img.css.append(
        "@keyframes onda{0%,30%,100%{opacity:.5}12%{opacity:1}}"
        "@keyframes pulso{0%{transform:scale(1);opacity:.9}100%{transform:scale(4);opacity:0}}"
        ".pulso{transform-box:fill-box;transform-origin:center;animation:pulso 2s ease-out infinite}"
    )
    # Em pé no computador (colunas), deitado no celular (linhas)
    faixas, por_faixa = (linhas, colunas) if celular else (colunas, linhas)
    for f in range(faixas):
        img.css.append(f".o{f}{{opacity:.6;animation:onda 5s {n(f * 0.07)}s infinite}}")
        apagados = acesos = ""
        for k in range(por_faixa):
            i = f * por_faixa + k
            px, py = (ox + k * passo, oy + f * passo) if celular else (ox + f * passo, oy + k * passo)
            bola = f"M{n(px - 3)} {n(py)}a3 3 0 1 0 6 0a3 3 0 1 0 -6 0"
            if i <= meu_ponto:
                acesos += bola
            else:
                apagados += bola
            if i == meu_ponto:
                eu = (px, py)
        if apagados:
            img.add(f'<path class="o{f}" d="{apagados}" fill="{GALHO}"/>')
        if acesos:
            img.add(f'<path d="{acesos}" fill="{LIMAO}"/>')
    img.add(f'<circle class="pulso" cx="{n(eu[0])}" cy="{n(eu[1])}" r="4" fill="none" stroke="{BRANCO}" stroke-width="1.2"/>')
    img.add(f'<circle cx="{n(eu[0])}" cy="{n(eu[1])}" r="4.6" fill="{BRANCO}"/>')
    legenda_y = oy + linhas * passo + 16
    img.add(f'<circle cx="{ox}" cy="{n(legenda_y - 5)}" r="4.6" fill="{BRANCO}"/>')
    img.texto(ox + 12, legenda_y, "minha posição", 14)
    img.texto(ox + (colunas - 1) * passo + 3, legenda_y, "1 ponto = 10 pessoas", 14, cor=SUAVE, ancora="fim")
    img.salvar("competicao-celular.svg" if celular else "competicao.svg")


# ---------------------------------------------------------------- 4. trabalho final
# De cada 100 clientes que iriam embora e foram contatados, quantos a ação
# precisa manter para se pagar? (números da minha apresentação do GCI)
ACOES = [
    ("SMS ou e-mail", 0.2, True),
    ("Ligação sem oferta", 11, True),
    ("Ligação + crédito de US$ 25", 38.6, False),
    ("Crédito automático de US$ 25", 55, False),
    ("Desconto de US$ 150 em aparelho", None, False),
]
DESTAQUES = [
    ("100 mil", ["contas analisadas,", "com 100 colunas"]),
    ("3×", ["mais churners do que ligar", "pela idade do aparelho"]),
    ("2%", ["da base, com maior risco,", "no piloto proposto"]),
]


def churn(celular=False):
    titulo = "Quem vai sair, e vale a pena ligar?"
    if celular:
        img, gx, gy, gl = Imagem(420, 690, titulo), 28, 372, 300
    else:
        img, gx, gy, gl = Imagem(860, 412, titulo), 390, 146, 370
    img.fundo(brilho=(0.1, 0.9))
    img.texto(28, 44, "GCI World 2026, Final Assignment", 16, 700, FOLHA)
    if celular:
        img.texto(28, 80, "Quem vai sair,", 26, 800)
        img.texto(28, 112, "e vale a pena ligar?", 26, 800)
    else:
        img.texto(28, 82, titulo, 27, 800)

    for i, (numero, linhas) in enumerate(DESTAQUES):
        if celular:
            y = 164 + i * 56
            img.texto(28, y + 4, numero, 28, 800, LIMAO)
            for k, frase in enumerate(linhas):
                img.texto(160, y - 9 + k * 19, frase, 14)
        else:
            y = 150 + i * 88
            img.texto(28, y, numero, 34, 800, LIMAO)
            for k, frase in enumerate(linhas):
                img.texto(28, y + 23 + k * 19, frase, 14)

    if celular:
        img.texto(gx, gy - 38, "Parcela dos clientes em risco que", 14, 700)
        img.texto(gx, gy - 19, "cada ação precisa manter para se pagar", 14, 700)
    else:
        img.texto(gx, gy - 14, "Parcela dos clientes em risco que", 15, 700)
        img.texto(gx, gy + 6, "cada ação precisa manter para se pagar", 15, 700)
        gy += 16
    img.css.append(
        "@keyframes cresce{0%{transform:scaleX(0)}14%,92%{transform:scaleX(1);opacity:1}"
        "99%{transform:scaleX(1);opacity:0}100%{transform:scaleX(0);opacity:0}}"
    )
    passo = 54 if celular else 42
    for i, (nome, valor, no_piloto) in enumerate(ACOES):
        y = gy + 22 + i * passo
        img.texto(gx, y, nome, 14, cor=BRANCO if no_piloto else SUAVE)
        largura = gl * (valor or 0) / 60
        if valor is None:
            img.texto(gx, y + 19, "não se paga", 14, 700, SUAVE)
            continue
        img.css.append(f".b{i}{{transform-origin:{gx}px 0;animation:cresce 9s {n(i * 0.25)}s infinite backwards}}")
        img.add(f'<rect class="b{i}" x="{gx}" y="{y + 8}" width="{n(max(largura, 3))}" height="12" rx="{3 if largura > 6 else 1}" fill="{LIMAO if no_piloto else GALHO}"/>')
        img.texto(gx + max(largura, 3) + 9, y + 19, f"{valor}%".replace(".", ","), 14, 700, LIMAO if no_piloto else SUAVE)
    y = gy + 22 + len(ACOES) * passo
    img.add(f'<rect x="{gx}" y="{y - 10}" width="12" height="12" rx="3" fill="{LIMAO}"/>')
    img.texto(gx + 20, y + 1, "ações que entram no piloto", 14)
    img.salvar("churn-celular.svg" if celular else "churn.svg")


# ---------------------------------------------------------------- 5. ferramentas
ETAPAS = [
    ("Dados", ["SQL", "Pandas", "NumPy"]),
    ("Exploração", ["Matplotlib", "Seaborn", "Jupyter"]),
    ("Modelagem", ["scikit-learn", "LightGBM", "XGBoost", "CatBoost"]),
    ("Validação", ["Cross-validation", "Optuna"]),
]
BASE = ["Python", "C", "Git", "Google Colab", "VS Code", "Claude Code"]


def ferramentas(celular=False):
    img = Imagem(420, 640, "Do dado ao modelo") if celular else Imagem(860, 270, "Do dado ao modelo")
    img.fundo(brilho=(0.7, 0.9))
    img.css.append("@keyframes flui{to{stroke-dashoffset:-1}}.flui{stroke-dasharray:.08 .92;animation:flui 5s linear infinite}")
    if celular:
        nos = [(38, 48 + i * 124) for i in range(4)]
        trilho = "M38 48V500"
    else:
        nos = [(38 + i * 208, 48) for i in range(4)]
        trilho = "M38 48H832"
    img.add(f'<path d="{trilho}" stroke="{GALHO}" stroke-width="2" opacity=".6"/>')
    for grossura, op in ((10, 0.15), (3, 1)):
        img.add(f'<g opacity="{op}"><path class="flui" pathLength="1" d="{trilho}" fill="none" stroke="{LIMAO}" stroke-width="{grossura}" stroke-linecap="round"/></g>')
    for i, ((x, y), (nome, itens)) in enumerate(zip(nos, ETAPAS)):
        img.css.append(
            f"@keyframes z{i}{{0%,{n(i * 25)}%{{stroke:{GALHO}}}{n(i * 25 + 3)}%{{stroke:{LIMAO}}}{n(min(i * 25 + 22, 99))}%,100%{{stroke:{GALHO}}}}}"
            f".z{i}{{animation:z{i} 5s infinite}}"
        )
        img.add(f'<circle class="z{i}" cx="{x}" cy="{y}" r="7" fill="{FUNDO}" stroke="{LIMAO}" stroke-width="3"/>')
        tx, ty = (64, y + 6) if celular else (x - 8, y + 44)
        img.texto(tx, ty, nome, 19, 800)
        if celular:  # dois itens por linha
            for k in range(0, len(itens), 2):
                img.texto(tx, ty + 28 + k * 12, ", ".join(itens[k:k + 2]) + ("," if k + 2 < len(itens) else ""), 16, cor=FOLHA)
        else:
            for k, item in enumerate(itens):
                img.texto(tx, ty + 28 + k * 22, item, 15, cor=FOLHA)
    if celular:
        img.add(f'<path d="M28 540H392" stroke="{LINHA}"/>')
        img.texto(28, 574, ", ".join(BASE[:4]) + ",", 15)
        img.texto(28, 600, ", ".join(BASE[4:]), 15)
    else:
        img.add(f'<path d="M30 212H830" stroke="{LINHA}"/>')
        for i, item in enumerate(BASE):
            antes = sum(len(b) for b in BASE[:i]) * 9 + i * 88
            img.texto(30 + antes, 243, item, 15, 700)
    img.salvar("ferramentas-celular.svg" if celular else "ferramentas.svg")


# ---------------------------------------------------------------- 6. projetos
def cartao(arquivo, titulo, linhas, desenho):
    img = Imagem(416, 168, titulo)
    img.fundo(brilho=(0.85, 0.5))
    img.altura = 176  # sobra transparente embaixo, para os cartões não grudarem
    img.texto(22, 46, titulo, 19, 800)
    for i, frase in enumerate(linhas):
        img.texto(22, 74 + i * 20, frase, 13.5, cor=SUAVE)
    desenho(img)
    img.salvar(arquivo)


def desenho_cobra(img):
    volta = "M284 44H380V84H332V124H284Z"
    img.add(f'<rect x="268" y="28" width="128" height="112" rx="8" fill="#0a1811"/>')
    img.css.append(
        "@keyframes anda{to{stroke-dashoffset:-1}}.anda{stroke-dasharray:.26 .74;animation:anda 6s linear infinite}"
        "@keyframes comida{0%,100%{r:5px}50%{r:7px}}.comida{animation:comida 1s infinite}"
    )
    img.add(f'<circle class="comida" cx="364" cy="112" r="6" fill="{BRANCO}"/>')
    img.add(f'<path class="anda" pathLength="1" d="{volta}" fill="none" stroke="{LIMAO}" stroke-width="13" stroke-linejoin="round" stroke-linecap="round"/>')


def desenho_calculadora(img):
    img.add('<rect x="282" y="20" width="106" height="130" rx="10" fill="#0a1811"/>')
    img.add(f'<rect x="291" y="29" width="88" height="28" rx="5" fill="{VERDE_ESCURO}"/>')
    for lin in range(4):
        for col in range(4):
            cor = GALHO if col == 3 else LINHA
            img.add(f'<rect x="{291 + col * 23}" y="{65 + lin * 20}" width="19" height="16" rx="4" fill="{cor}"/>')
    # 6, 7... quem sabe, sabe
    cena = [("6", "6", (2, 1), 0, 0.8), ("6×", "×", (3, 1), 0.8, 1.5), ("6×7", "7", (0, 0), 1.5, 4.7), ("42", "=", (3, 3), 4.7, 6)]
    img.css.append(
        "@keyframes seis{0%,100%{transform:translateY(-3px)}50%{transform:translateY(3px)}}"
        ".seis{animation:seis .8s ease-in-out infinite}.sete{animation:seis .8s -.4s ease-in-out infinite}"
    )
    for i, (visor, tecla, (col, lin), inicio, fim) in enumerate(cena):
        img.janela(f"k{i}", inicio, fim, 6, parado=i == 2)
        x, y = 291 + col * 23, 65 + lin * 20
        img.add(f'<rect class="k{i}" x="{x}" y="{y}" width="19" height="16" rx="4" fill="{LIMAO}"/>')
        img.texto(x + 9.5, y + 12, tecla, 11, 800, FUNDO, "meio", f'class="k{i}"')
        if visor == "6×7":
            img.add('<g class="k2">')
            img.texto(351, 49, "6", 18, 800, LIMAO, "fim", 'class="seis"')
            img.texto(362, 49, "×", 18, 800, BRANCO, "fim")
            img.texto(373, 49, "7", 18, 800, LIMAO, "fim", 'class="sete"')
            img.add("</g>")
        else:
            img.texto(373, 49, visor, 18, 800, BRANCO, "fim", f'class="k{i}"')


def desenho_pastas(img):
    img.css.append(
        "@keyframes cai{0%{transform:translate(var(--x),-14px);opacity:0}12%{opacity:1}"
        "55%{transform:none;opacity:1}65%,100%{transform:translateY(14px);opacity:0}}"
    )
    for i, (ext, x) in enumerate((("jpg", 272), ("pdf", 316), ("mp3", 360))):
        for k in range(2):
            j = i + k * 3
            desvio = (44, -44, -30, 88, 20, -88)[j]
            img.css.append(f".a{j}{{--x:{desvio}px;opacity:{1 - k};animation:cai 4.2s {n(j * 0.7)}s infinite backwards}}")
            img.add(f'<g class="a{j}"><rect x="{x + 6}" y="50" width="24" height="30" rx="3" fill="{BRANCO}"/>'
                    f'<path d="M{x + 11} 60h14M{x + 11} 66h14M{x + 11} 72h8" stroke="{GALHO}" stroke-width="2"/></g>')
        img.add(f'<path d="M{x} 96q0-4 4-4h9l4 5h15q4 0 4 4v23q0 4-4 4h-28q-4 0-4-4z" fill="{LIMAO}"/>')
        img.texto(x + 18, 146, ext, 13, 700, BRANCO, "meio")


def desenho_senha(img):
    sorteio = random.Random(43)
    simbolos = "abcdefghkmnpqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ23456789!@#$%&*"
    final = "gT7#mQ2&"
    img.add(f'<rect x="262" y="58" width="134" height="44" rx="8" fill="#0a1811"/>')
    total = 6
    for i, letra in enumerate(final):
        x, certa = 279 + i * 14.4, 0.8 + i * 0.35
        trocas = 4
        for k in range(trocas):  # embaralha antes de parar na letra certa
            img.janela(f"s{i}{k}", certa * k / trocas, certa * (k + 1) / trocas, total)
            img.texto(x, 87, sorteio.choice(simbolos), 21, 700, GALHO, "meio", f'class="s{i}{k}"')
        img.janela(f"s{i}f", certa, total, total, parado=True)
        img.texto(x, 87, letra, 21, 700, LIMAO, "meio", f'class="s{i}f"')
    img.css.append("@keyframes forca{0%{transform:scaleX(0)}60%,100%{transform:scaleX(1)}}.forca{transform-origin:262px 0;animation:forca 6s infinite}")
    img.add(f'<rect x="262" y="112" width="134" height="5" rx="2.5" fill="{LINHA}"/>')
    img.add(f'<rect class="forca" x="262" y="112" width="134" height="5" rx="2.5" fill="{LIMAO}"/>')


def desenho_forca(img):
    img.add(f'<path d="M276 112H316M290 112V32H336V42" fill="none" stroke="{GALHO}" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>')
    total = 7
    corpo = [f'<circle cx="336" cy="51" r="8" fill="none"/>', '<path d="M336 60V84"/>', '<path d="M336 66L325 76M336 66L347 76"/>']
    for i, parte in enumerate(corpo):
        img.janela(f"c{i}", 1 + i * 1.6, total, total, parado=True)
        img.add(f'<g class="c{i}" stroke="{BRANCO}" stroke-width="3" fill="none" stroke-linecap="round">{parte}</g>')
    ordem = {"P": 0.4, "A": 1.8, "N": 2.6, "D": 3.4, "S": 5}
    for i, letra in enumerate("PANDAS"):
        x = 278 + i * 21
        img.add(f'<path d="M{x - 7} 146h14" stroke="{SUAVE}" stroke-width="2"/>')
        if f"w{letra}" not in "".join(img.css):
            img.janela(f"w{letra}", ordem[letra], total, total, parado=True)
        img.texto(x, 141, letra, 18, 800, LIMAO, "meio", f'class="w{letra}"')


def desenho_codigo(img):
    img.add('<rect x="262" y="26" width="134" height="116" rx="8" fill="#0a1811"/>')
    linhas = [(0, 40, LIMAO), (44, 50, BRANCO), (12, 30, GALHO), (12, 72, SUAVE), (24, 56, GALHO), (0, 34, LIMAO), (12, 88, SUAVE)]
    alturas = [44, 44, 60, 76, 92, 108, 124]
    img.css.append("@keyframes digita{0%{transform:scaleX(0)}10%,92%{transform:scaleX(1);opacity:1}100%{transform:scaleX(1);opacity:0}}")
    for i, ((recuo, tam, cor), y) in enumerate(zip(linhas, alturas)):
        x = 276 + recuo
        img.css.append(f".d{i}{{transform-origin:{x}px 0;animation:digita 6s {n(i * 0.35)}s infinite backwards}}")
        img.add(f'<rect class="d{i}" x="{x}" y="{y - 3}" width="{tam}" height="6" rx="3" fill="{cor}"/>')


def botao():
    img = Imagem(330, 52, "Vamos conversar no LinkedIn")
    img.css.append("@keyframes seta{0%,100%{transform:none}50%{transform:translateX(5px)}}.seta{animation:seta 1.6s ease-in-out infinite}")
    img.add(f'<rect width="330" height="52" rx="26" fill="{LIMAO}"/>')
    img.texto(26, 32, "Vamos conversar no LinkedIn", 15, 800, FUNDO)
    img.add(f'<path class="seta" d="M282 26h18M293 19l7 7l-7 7" fill="none" stroke="{FUNDO}" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>')
    img.salvar("botao-linkedin.svg")


if __name__ == "__main__":
    dados = treinar()
    for celular in (False, True):
        capa(celular)
        modelo_aprendendo(dados, celular)
        competicao(celular)
        churn(celular)
        ferramentas(celular)
    cartao("projeto-snake.svg", "Snake Game", ["A cobra é uma lista de", "posições: anda ganhando", "uma cabeça e perdendo a", "ponta do rabo"], desenho_cobra)
    cartao("projeto-calculadora.svg", "Calculadora", ["Interface com tkinter,", "atalhos de teclado e", "contas feitas passo a", "passo, sem usar eval"], desenho_calculadora)
    cartao("projeto-organizador.svg", "Organizador", ["Separa a pasta Downloads", "por tipo de arquivo e", "mostra o plano antes de", "mover qualquer coisa"], desenho_pastas)
    cartao("projeto-senhas.svg", "Gerador de Senhas", ["Usa o módulo secrets,", "feito para segurança, e", "calcula a força de cada", "senha em bits"], desenho_senha)
    cartao("projeto-forca.svg", "Jogo da Forca", ["Joga no terminal, sorteia", "temas em português e", "entende letras com e", "sem acento"], desenho_forca)
    cartao("projeto-visuais.svg", "Este README", ["O script que treina o", "modelo lá de cima e", "desenha cada animação", "desta página"], desenho_codigo)
    botao()
