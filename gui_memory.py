"""memfield 3D 记忆场原生 GUI（PyQt5 裸 GL，非 web）
数据: fieldd 落盘 data/field_live.json + field_live_vecs.npz（真 atoms/edges/向量）
布局: bge 1024 维 PCA→3D 语义空间（相似记忆聚簇，非演示版球壳摆位）
算法: 点击点火调 core.Field.spread 真束状扩散；衰减滑条按 core 幂律现算
视觉: viz_memory.html 移植——词 sprite 图集 / 加法发光 / 弧线边 / 流光 / 星尘 / 球壳
"""
from __future__ import annotations
import os

import json
import sys
import time
from pathlib import Path

import numpy as np
from OpenGL import GL
from PyQt5.QtCore import QMargins, Qt, QTimer
from PyQt5.QtGui import (
    QColor,
    QFont,
    QImage,
    QMatrix4x4,
    QOpenGLBuffer,
    QOpenGLShader,
    QOpenGLShaderProgram,
    QOpenGLTexture,
    QPainter,
    QPen,
    QRadialGradient,
    QVector3D,
)
from PyQt5.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QOpenGLWidget,
    QPushButton,
    QSlider,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from core import ALPHA_S, STRENGTH_FLOOR, Field

STATE = "data/field_live.json"
VECS = "data/field_live_vecs.npz"
R = 300.0                    # 语义球半径（549 词拉开间距）
ETC = {"structural": (0.42, 0.75, 1.00), "coactive": (0.30, 0.58, 1.00), "probed": (1.00, 0.55, 0.95)}
WHO_COL = {"user": (0.56, 0.95, 1.00), "assistant": (0.58, 0.92, 0.80), "": (1.00, 0.87, 0.56)}


def decay_S(S0: float, days: float) -> float:
    return S0 * (1.0 + days / 7.0) ** (-ALPHA_S)


def icos_edges(r: float):
    """icosahedron 12 顶点 30 边（球壳网格用）"""
    p = (1 + 5 ** .5) / 2
    v = np.array([[sx, sy * p, 0] for sx in (1, -1) for sy in (1, -1)]
                 + [[0, sx, sy * p] for sx in (1, -1) for sy in (1, -1)]
                 + [[sx * p, 0, sy] for sx in (1, -1) for sy in (1, -1)], dtype=np.float64)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    v *= r
    seg = []
    for i in range(12):
        d = np.linalg.norm(v - v[i], axis=1)
        for j in np.argsort(d)[1:6]:           # 最近 5 邻 = icos 拓扑
            if i < int(j):
                seg += [v[i].tolist(), v[int(j)].tolist()]
    return np.array(seg, dtype=np.float32)


class Node:
    __slots__ = (
        "aid",
        "aspect",
        "col",
        "deg",
        "flash",
        "label",
        "n_rein",
        "pos",
        "pulse",
        "screen",
        "strength",
        "uv",
        "vec",
        "what",
        "when",
        "who",
    )

    def __init__(self, aid, slots, pos, col, vec, strength, n_rein):
        self.aid, self.who, self.what = aid, slots.get("who", ""), slots.get("what", "")
        self.label = self.what[:14] + ("…" if len(self.what) > 14 else "")
        self.when = slots.get("when", 0)
        self.pos, self.col, self.vec = pos, col, vec
        self.strength, self.n_rein = strength, n_rein
        self.uv = self.aspect = self.deg = 0
        self.flash = self.pulse = 0.0
        self.screen = (0.0, 0.0)


class FieldGL(QOpenGLWidget):
    def __init__(self):
        super().__init__()
        self.setMouseTracking(True)
        self.az, self.el, self.dist, self.pan = 0.6, 0.42, 860.0, np.zeros(3)
        self.mode = "recall"
        self.days = 0.0
        self.t0 = time.time()
        self.drag = None
        self.auto_rot = True
        self.prog_bill = self.prog_edge = self.prog_flat = self.prog_star = self.prog_spark = None
        self.buf_bill = self.buf_edge = self.buf_shell = self.buf_star = self.buf_star2 = self.buf_spark = None
        self.tex_atlas = None
        self._glow_uv = (0, 0, 0, 0)
        self._star2 = np.zeros((0, 3), np.float32)
        self._edge_n = 0
        self._q1, self._q2 = 1e9, 0.0    # 度数分层阈（reload 现算）
        self.nodes: list[Node] = []
        self.edges: list[tuple[int, int, str, float]] = []   # (aid_i, aid_j, etype, conf)
        self.fld = Field()
        self.last_mtime = 0.0
        self.mvp = QMatrix4x4()
        self.sparks: list = []       # [(edge_idx, t0, dur)]
        self.on_stats = lambda a, e, act=0.0: None
        self.on_pick = lambda n: None
        QTimer(self, interval=16, timeout=self.tick).start()

    # ── 数据装载 ───────────────────────────────────────────────
    def reload(self):
        mt = os.path.getmtime(STATE)
        if mt == self.last_mtime and self.nodes:   # 文件没变不重建（保 pulse/flash 动画）
            return
        import fieldd
        fld = Field()
        fieldd.load(fld)
        st = json.loads(Path(STATE).read_text(encoding="utf-8"))
        vecs = np.load(VECS, allow_pickle=False)["vecs"]
        self.fld = fld

        # 布局：html 三层球壳同构——PCA 只取语义方向，半径按度数分层
        # （hub top30% 内壳=大词 / mid 40-70% 中壳 / 长尾外壳=小词，层内黄金角散开）
        ids = [a["id"] for a in st["atoms"]]
        rows = [a["vec"] for a in st["atoms"]]
        have = [i for i, r in enumerate(rows) if r is not None and r < len(vecs)]
        X = vecs[[rows[i] for i in have]].astype(np.float64)
        X -= X.mean(0)
        _, _, Vt = np.linalg.svd(X, full_matrices=False)
        # 布局：三层球壳（hub 内 / mid 中 / 长尾外），层内斐波那契球全球均匀——
        # 槽位顺序 = PCA 第一主成分排序（语义相近的词球面相邻），html CORE/TREE/SUB 同构
        p1 = X @ Vt[0]
        sem = {ids[have[i]]: float(p1[i]) for i in range(len(have))}
        rng = np.random.default_rng(7)
        degc: dict[int, int] = {}
        for e in fld.edges.values():
            degc[e.src] = degc.get(e.src, 0) + 1
            degc[e.dst] = degc.get(e.dst, 0) + 1
        dv = np.array(sorted(degc.get(a["id"], 0) for a in st["atoms"]))
        self._q1, self._q2 = np.percentile(dv, [70, 40])    # 供词尺寸分层
        layers: list[list[int]] = [[], [], []]
        for a in st["atoms"]:
            deg = degc.get(a["id"], 0)
            layers[0 if deg >= self._q1 else 1 if deg >= self._q2 else 2].append(a["id"])

        def fib_dirs(n: int) -> np.ndarray:   # 黄金螺旋：n 点全球均匀铺开
            i = np.arange(n) + .5
            ph = np.arccos(1 - 2 * i / n)
            th = np.pi * (1 + 5 ** .5) * i
            return np.stack([np.cos(th) * np.sin(ph), np.sin(th) * np.sin(ph), np.cos(ph)], 1)

        radius = [R * .62, R * .82, R * 1.0]   # 内层撑大：词多的层给更大球面
        pos_of: dict[int, np.ndarray] = {}
        for la, lst in enumerate(layers):
            lst.sort(key=lambda aid: sem.get(aid, rng.random() * 1e9))
            for s_, (aid, d) in enumerate(zip(lst, fib_dirs(len(lst)))):
                rr = radius[la] * (.88 + .24 * ((s_ * .618) % 1.0))   # 层内散开
                pos_of[aid] = d * rr
        self.nodes = []
        for a in st["atoms"]:
            p_ = pos_of.get(a["id"])
            if p_ is None:                    # 无向量原子：外壳随机位
                d = rng.normal(size=3)
                d /= np.linalg.norm(d)
                p_ = d * R
            n = Node(a["id"], a["slots"], p_.astype(np.float32),
                     WHO_COL.get(a["slots"].get("who", ""), (1, 1, 1)),
                     a["vec"], a["w"]["strength"], a["n_reinforced"])
            n.deg = degc.get(a["id"], 0)
            self.nodes.append(n)
        self.edges = []
        degs = {n.aid: i for i, n in enumerate(self.nodes)}
        # 边照 html 演示页：只画骨架——structural 全留 + coactive 每端点 confidence top2
        # （833 条全画就是乱麻，html 好看正因只有 ~80 条精选边）
        used: dict[int, int] = {}
        co = sorted((e for e in fld.edges.values() if e.etype == "coactive"),
                    key=lambda e: -e.w["confidence"])
        for e in [x for x in fld.edges.values() if x.etype != "coactive"] + co:
            if e.etype == "coactive":
                if used.get(e.src, 0) >= 2 or used.get(e.dst, 0) >= 2:
                    continue
                used[e.src] = used.get(e.src, 0) + 1
                used[e.dst] = used.get(e.dst, 0) + 1
            i, j = degs.get(e.src), degs.get(e.dst)
            if i is not None and j is not None:
                self.edges.append((i, j, e.etype, e.w["confidence"]))
        # 孤点补边：零骨架边的节点补其最高 confidence 一条边（消灭"记忆没连接"感）
        covered = {i for i, j, _et, _c in self.edges} | {j for i, j, _et, _c in self.edges}
        if len(covered) < len(self.nodes):
            by_conf = sorted(fld.edges.values(), key=lambda e: -e.w["confidence"])
            for idx_, nd_ in enumerate(self.nodes):
                if idx_ in covered:
                    continue
                for e in by_conf:
                    if e.src != nd_.aid and e.dst != nd_.aid:
                        continue
                    j = degs.get(e.dst if e.src == nd_.aid else e.src)
                    if j is not None and j != idx_:
                        self.edges.append((idx_, j, e.etype, e.w["confidence"]))
                        covered.add(idx_)
                        break
        self.last_mtime = mt
        self.on_stats(len(self.nodes), len(self.edges))
        if self.prog_bill:            # GL 已就绪则立即重建缓冲
            self._build_static()
            self._build_atlas()

    def idx(self, aid: int) -> int | None:
        for i, n in enumerate(self.nodes):
            if n.aid == aid:
                return i
        return None

    # ── GL 初始化 ──────────────────────────────────────────────
    def _prog(self, vs: str, fs: str) -> QOpenGLShaderProgram:
        p = QOpenGLShaderProgram(self)
        p.addShaderFromSourceCode(QOpenGLShader.Vertex, vs)
        p.addShaderFromSourceCode(QOpenGLShader.Fragment, fs)
        if not p.link():
            raise RuntimeError(f"shader link 失败: {p.log()}")
        return p

    def initializeGL(self):
        self.prog_bill = self._prog(
            "#version 120\nattribute vec3 aPos;attribute vec2 aCorner;attribute vec4 aUV;"
            "attribute float aSize;attribute float aAspect;attribute vec3 aCol;attribute float aBright;"
            "uniform mat4 mvp;uniform vec3 camR;uniform vec3 camU;varying vec2 vUV;varying vec3 vC;"
            "void main(){vUV=aUV.xy+aCorner*aUV.zw;vC=aCol*aBright;"
            "vec3 w=camR*(aCorner.x-.5)*aSize*aAspect+camU*(aCorner.y-.5)*aSize;"
            "gl_Position=mvp*vec4(aPos+w,1.);}",
            "#version 120\nuniform sampler2D tex;varying vec2 vUV;varying vec3 vC;"
            "void main(){vec4 t=texture2D(tex,vUV);gl_FragColor=vec4(t.rgb*vC,t.a);}")
        self.prog_edge = self._prog(
            "#version 120\nattribute vec3 aPos;attribute vec4 aCol;uniform mat4 mvp;uniform mat4 view;"
            "varying vec4 vC;void main(){vC=aCol;vec4 vp=view*vec4(aPos,1.);"
            "vC.a*=exp(-max(-vp.z-95.,0.)*0.004);gl_Position=mvp*vec4(aPos,1.);}",
            "#version 120\nvarying vec4 vC;void main(){gl_FragColor=vC;}")
        self.prog_flat = self._prog(
            "#version 120\nattribute vec3 aPos;uniform mat4 mvp;void main(){gl_Position=mvp*vec4(aPos,1.);}",
            "#version 120\nuniform vec4 uCol;void main(){gl_FragColor=uCol;}")
        self.prog_star = self._prog(
            "#version 120\nattribute vec3 aPos;uniform mat4 mvp;void main(){gl_Position=mvp*vec4(aPos,1.);"
            "gl_PointSize=2.0;}",
            "#version 120\nuniform float uA;void main(){vec2 d=gl_PointCoord-.5;"
            "gl_FragColor=vec4(vec3(.4,.78,.91),uA*(1.-length(d)*2.));}")
        self.prog_spark = self._prog(
            "#version 120\nattribute vec3 aPos;attribute vec3 aCol;attribute float aSize;"
            "uniform mat4 mvp;varying vec3 vC;void main(){vC=aCol;gl_Position=mvp*vec4(aPos,1.);"
            "gl_PointSize=aSize;}",
            "#version 120\nvarying vec3 vC;void main(){vec2 d=gl_PointCoord-.5;"
            "gl_FragColor=vec4(vC,(1.-length(d)*2.)*.95);}")
        self.buf_bill = QOpenGLBuffer(QOpenGLBuffer.VertexBuffer)
        self.buf_bill.create()
        self.buf_edge = QOpenGLBuffer(QOpenGLBuffer.VertexBuffer)
        self.buf_edge.create()
        self.buf_shell = QOpenGLBuffer(QOpenGLBuffer.VertexBuffer)
        self.buf_shell.create()
        self.buf_star = QOpenGLBuffer(QOpenGLBuffer.VertexBuffer)
        self.buf_star.create()
        self.buf_star2 = QOpenGLBuffer(QOpenGLBuffer.VertexBuffer)
        self.buf_star2.create()
        self.buf_spark = QOpenGLBuffer(QOpenGLBuffer.VertexBuffer)
        self.buf_spark.create()
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_ONE, GL.GL_ONE)
        self.reload()

    def _build_static(self):
        # 边（弧线 16 段；interleave pos3+col4 = 7 float/vertex）
        seg = []
        P = np.array([n.pos for n in self.nodes]) if self.nodes else np.zeros((0, 3))
        for i, j, et, conf in self.edges:
            pa, pb = P[i], P[j]
            mid = ((pa + pb) * .5) / (np.linalg.norm(pa + pb) + 1e-9) * max(np.linalg.norm(pa), np.linalg.norm(pb)) * .92
            t = np.linspace(0, 1, 16)[:, None]
            bez = (1 - t) ** 2 * pa + 2 * (1 - t) * t * mid + t ** 2 * pb
            c = ETC.get(et, (1, 1, 1))
            a = 0.07 + conf * 0.22
            for k in range(15):
                seg += [(*bez[k].tolist(), *c, a), (*bez[k + 1].tolist(), *c, a)]
        arr = np.array(seg, np.float32) if seg else np.zeros((0, 7), np.float32)
        self.buf_edge.bind(); self.buf_edge.allocate(arr.tobytes(), arr.nbytes); self.buf_edge.release()
        self._edge_n = len(arr)
        # 星尘两层 + 双球壳
        rng = np.random.default_rng(3)
        star = ((rng.random((500, 3)) - .5) * 1500).astype(np.float32)
        self.buf_star.bind(); self.buf_star.allocate(star.tobytes(), star.nbytes); self.buf_star.release()
        self._star2 = ((rng.random((200, 3)) - .5) * 700).astype(np.float32)
        self.buf_star2.bind(); self.buf_star2.allocate(self._star2.tobytes(), self._star2.nbytes); self.buf_star2.release()
        shell = np.concatenate([icos_edges(350), icos_edges(420)]).astype(np.float32)
        self.buf_shell.bind(); self.buf_shell.allocate(shell.tobytes(), shell.nbytes); self.buf_shell.release()

    def _build_atlas(self):
        """词纹理图集：QPainter 逐词烘焙（发光+白芯），行式排布"""
        AH, MAXW = 96, 4096
        font = QFont("Noto Sans Mono CJK SC", 40)
        font.setBold(True)
        img = QImage(4096, max(4096, ((len(self.nodes) + 20) // 42 + 2) * AH), QImage.Format_ARGB32)
        img.fill(Qt.transparent)
        p = QPainter(img)
        p.setFont(font)
        x = y = 0
        # 0 号 tile = 白色径向 glow（点火光晕/流光通用）
        p.drawImage(0, 0, self._glow_img(128, QColor(255, 255, 255)))
        self._glow_uv = (0.0, 0.0, 128 / img.width(), 128 / img.height())
        x = 140
        for n in self.nodes:
            w = int(min(MAXW - 8, max(96, n.label and (p.fontMetrics().horizontalAdvance(n.label) + 60) or 96)))
            if x + w > MAXW:
                x, y = 0, y + AH
            col = QColor(int(n.col[0] * 255), int(n.col[1] * 255), int(n.col[2] * 255))
            tile = self._word_img(w, AH, n.label, col)
            p.drawImage(x, y, tile)
            n.uv = (x / img.width(), y / img.height(), w / img.width(), AH / img.height())
            n.aspect = w / AH
            x += w
        p.end()
        if self.tex_atlas:
            self.tex_atlas.destroy()
        self.tex_atlas = QOpenGLTexture(img.mirrored(False, True))
        self.tex_atlas.setMinificationFilter(QOpenGLTexture.Linear)
        self.tex_atlas.setMagnificationFilter(QOpenGLTexture.Linear)

    @staticmethod
    def _glow_img(size: int, col: QColor) -> QImage:
        img = QImage(size, size, QImage.Format_ARGB32)
        img.fill(Qt.transparent)
        p = QPainter(img)
        g = QRadialGradient(size / 2, size / 2, size / 2)
        g.setColorAt(0, QColor(255, 255, 255, 255))
        g.setColorAt(.3, QColor(col.red(), col.green(), col.blue(), 115))
        g.setColorAt(1, QColor(0, 0, 0, 0))
        p.fillRect(img.rect(), g)
        p.end()
        return img

    @staticmethod
    def _word_img(w: int, h: int, text: str, col: QColor) -> QImage:
        img = QImage(w, h, QImage.Format_ARGB32)
        img.fill(Qt.transparent)
        p = QPainter(img)
        f = QFont("Noto Sans Mono CJK SC", 40)
        f.setBold(True)
        p.setFont(f)
        p.setPen(QPen(QColor(col.red(), col.green(), col.blue(), 150)))
        p.drawText(img.rect(), Qt.AlignCenter, text)
        p.setPen(QPen(QColor(255, 255, 255, 235)))
        p.drawText(img.rect(), Qt.AlignCenter, text)
        p.end()
        return img

    # ── 相机与矩阵 ─────────────────────────────────────────────
    def cam(self):
        ce, se, ca, sa = np.cos(self.el), np.sin(self.el), np.cos(self.az), np.sin(self.az)
        eye = np.array([ca * ce * self.dist, se * self.dist, sa * ce * self.dist]) + self.pan
        fwd = -eye / np.linalg.norm(eye)
        up = np.array([0., 1., 0.]) if abs(fwd[1]) < .99 else np.array([0., 0., 1.])
        right = np.cross(fwd, up); right /= np.linalg.norm(right)
        up2 = np.cross(right, fwd)
        return eye, fwd, right, up2

    def mats(self, w: int, h: int):
        eye, fwd, right, up = self.cam()
        view = QMatrix4x4()
        view.lookAt(_qv(eye), _qv(eye + fwd), _qv(up))
        proj = QMatrix4x4()
        proj.perspective(55.0, w / max(h, 1), .1, 4000.)
        mvp = proj * view
        return view, mvp, right, up

    # ── 渲染 ───────────────────────────────────────────────────
    def paintGL(self):
        GL.glClearColor(0.016, 0.031, 0.08, 1)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
        w, h = self.width(), self.height()
        view, mvp, camR, camU = self.mats(w, h)
        self.view_m, self.mvp = view, mvp

        # 球壳
        self.prog_flat.bind(); self.prog_flat.setUniformValue("mvp", mvp)
        self.buf_shell.bind()
        self.prog_flat.enableAttributeArray("aPos")
        self.prog_flat.setAttributeBuffer("aPos", GL.GL_FLOAT, 0, 3)
        self.prog_flat.setUniformValue("uCol", QColor(14, 74, 99, 70))
        GL.glDrawArrays(GL.GL_LINES, 0, 60)
        self.prog_flat.setUniformValue("uCol", QColor(10, 48, 80, 40))
        GL.glDrawArrays(GL.GL_LINES, 60, 60)
        self.buf_shell.release(); self.prog_flat.release()

        # 星尘
        self.prog_star.bind(); self.prog_star.setUniformValue("mvp", mvp)
        self.buf_star.bind()
        self.prog_star.enableAttributeArray("aPos")
        self.prog_star.setAttributeBuffer("aPos", GL.GL_FLOAT, 0, 3)
        self.prog_star.setUniformValue("uA", .3)
        GL.glDrawArrays(GL.GL_POINTS, 0, 500)
        self.buf_star.release()
        self.buf_star2.bind()
        self.prog_star.setAttributeBuffer("aPos", GL.GL_FLOAT, 0, 3)
        self.prog_star.setUniformValue("uA", .2)
        GL.glDrawArrays(GL.GL_POINTS, 0, 200)
        self.buf_star2.release(); self.prog_star.release()

        # 边
        if self._edge_n:
            self.prog_edge.bind()
            self.prog_edge.setUniformValue("mvp", mvp); self.prog_edge.setUniformValue("view", view)
            self.buf_edge.bind()
            for name, off, size in (("aPos", 0, 3), ("aCol", 12, 4)):
                self.prog_edge.enableAttributeArray(name)
                self.prog_edge.setAttributeBuffer(name, GL.GL_FLOAT, off, size, 28)
            GL.glDrawArrays(GL.GL_LINES, 0, self._edge_n)
            self.buf_edge.release(); self.prog_edge.release()

        # 词 sprite（glow 层 + 标签层）+ 流光
        self._draw_nodes(mvp, camR, camU)
        self._draw_sparks(mvp)

    def _draw_nodes(self, mvp, camR, camU):
        t = time.time() - self.t0
        n = len(self.nodes)
        if not n:
            return
        # attrs: pos3 corner2 uv4 size1 aspect1 col3 bright1 = 15 float，每节点 glow+label 两 quad = 12 顶点
        va = np.zeros((n * 12, 15), np.float32)
        mvp_np = _m2n(mvp)
        W, H = self.width(), self.height()
        for k, nd in enumerate(self.nodes):
            s_now = decay_S(nd.strength, self.days)
            hot = min(s_now, 1.4) / 1.4
            dead = s_now < STRENGTH_FLOOR
            pos = nd.pos + np.array([0., np.sin(t * .7 + k * 1.31) * 2.2, 0.])
            va[k * 12:k * 12 + 12, 0:3] = pos
            pulse = 1 + np.sin(min(nd.pulse, 1) * np.pi) * 2.2
            glow_c = (0.35, 0.27, 0.35) if dead else nd.col
            bright = 0.3 if dead else 0.45 + hot * .55 + nd.flash
            hub, mid = nd.deg >= self._q1, nd.deg >= self._q2
            base_g = 19.0 if hub else 13.5 if mid else 10.0
            _quad(va[k * 12:k * 12 + 6], self._glow_uv, base_g * pulse, 1.0, (*glow_c, bright * .8))
            lb = 0.3 if dead else 0.55 + hot * .5 + nd.flash * 1.5
            lab_s = 10.0 if hub else 7.5 if mid else 6.0
            _quad(va[k * 12 + 6:k * 12 + 12], nd.uv, lab_s, nd.aspect, (1, 1, 1, lb))
            sp = nd.pos @ mvp_np[:3, :3].T + mvp_np[:3, 3]
            nd.screen = ((sp[0] / sp[2] * .5 + .5) * W, (-sp[1] / sp[2] * .5 + .5) * H) if sp[2] > 1e-6 else (0., 0.)
        self.prog_bill.bind()
        self.prog_bill.setUniformValue("mvp", mvp)
        self.prog_bill.setUniformValue("camR", _qv(camR))
        self.prog_bill.setUniformValue("camU", _qv(camU))
        self.tex_atlas.bind()
        self.buf_bill.bind(); self.buf_bill.allocate(va.tobytes(), va.nbytes)
        for name, size, off in (("aPos", 3, 0), ("aCorner", 2, 12), ("aUV", 4, 20), ("aSize", 1, 36),
                                ("aAspect", 1, 40), ("aCol", 3, 44), ("aBright", 1, 56)):
            self.prog_bill.enableAttributeArray(name)
            self.prog_bill.setAttributeBuffer(name, GL.GL_FLOAT, off, size, 60)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, n * 12)
        self.buf_bill.release(); self.prog_bill.release()

    def _draw_sparks(self, mvp):
        if not self.sparks:
            return
        t = time.time()
        P = np.array([n.pos for n in self.nodes])
        rows = []
        for e_i, t0, dur in self.sparks:
            if t - t0 > dur or t < t0:
                continue
            i, j, et, _conf = self.edges[e_i]
            pa, pb = P[i], P[j]
            mid = ((pa + pb) * .5) / (np.linalg.norm(pa + pb) + 1e-9) * max(np.linalg.norm(pa), np.linalg.norm(pb)) * .92
            q = (t - t0) / dur
            tt = q
            bez = (1 - tt) ** 2 * pa + 2 * (1 - tt) * tt * mid + tt ** 2 * pb
            rows.append((bez.tolist(), list(ETC.get(et, (1, 1, 1))) + [max(9, 14 * (1 - q))]))
        self.sparks = [s for s in self.sparks if t - s[1] <= s[2] and t >= s[1] - 5]
        if not rows:
            return
        arr = np.array([p + c for p, c in rows], np.float32)
        self.prog_spark.bind(); self.prog_spark.setUniformValue("mvp", mvp)
        self.buf_spark.bind(); self.buf_spark.allocate(arr.tobytes(), arr.nbytes)
        for name, size, off in (("aPos", 3, 0), ("aCol", 3, 12), ("aSize", 1, 24)):
            self.prog_spark.enableAttributeArray(name)
            self.prog_spark.setAttributeBuffer(name, GL.GL_FLOAT, off, size, 28)
        GL.glDrawArrays(GL.GL_POINTS, 0, len(rows))
        self.buf_spark.release(); self.prog_spark.release()

    # ── 交互 ───────────────────────────────────────────────────
    def tick(self):
        if self.auto_rot and not self.drag:
            self.az += 0.0022
        for nd in self.nodes:
            nd.pulse = max(0.0, nd.pulse - 1 / 30)
            nd.flash = max(0.0, nd.flash - 1 / 15)
        self.update()

    def mouseMoveEvent(self, e):
        if self.drag:
            dx, dy = e.x() - self.drag[0], e.y() - self.drag[1]
            if self.drag[2] == "rot":
                self.az -= dx * .006; self.el = float(np.clip(self.el + dy * .005, -1.4, 1.4))
            self.drag = (e.x(), e.y(), self.drag[2])
            return
        best, bd = None, 40.
        for nd in self.nodes:
            d = ((nd.screen[0] - e.x()) ** 2 + (nd.screen[1] - e.y()) ** 2) ** .5
            if d < bd:
                bd, best = d, nd
        if best:                    # hover 预亮：帮瞄准，点哪颗一目了然
            best.flash = max(best.flash, .35)
            QToolTip.showText(e.globalPos(), best.label, self)

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            best, bd = None, 48.
            for nd in self.nodes:
                d = ((nd.screen[0] - e.x()) ** 2 + (nd.screen[1] - e.y()) ** 2) ** .5
                if d < bd:
                    bd, best = d, nd
            if best:
                self.fire(best)
                self.on_pick(best)
                return
        self.drag = (e.x(), e.y(), "rot")

    def mouseReleaseEvent(self, e):
        self.drag = None

    def wheelEvent(self, e):
        self.dist = float(np.clip(self.dist * (1 - e.angleDelta().y() * .001), 150, 2400))

    # ── 点火（core.Field.spread 真算） ─────────────────────────
    def fire(self, nd: Node):
        total = self.fld.spread({nd.aid: 1.0}, mode=self.mode)
        order = sorted(total.items(), key=lambda kv: -kv[1])[:80]
        lit = set()
        t = time.time()
        for rank, (aid, v) in enumerate(order):
            i = self.idx(aid)
            if i is None:
                continue
            self.nodes[i].pulse = 1.0
            self.nodes[i].flash = min(1.2, v * 1.5)
            lit.add(i)
        for e_i, (i, j, et, conf) in enumerate(self.edges):
            if i in lit and j in lit:
                for k in range(4):
                    self.sparks.append((e_i, t + rank_delay(k) + np.random.random() * .2, .5))
        self.fld.reinforce(nd.aid)
        self.on_stats(len(self.nodes), len(self.edges), sum(total.values()))

    def reset_cam(self):
        self.az, self.el, self.dist, self.pan = 0.6, 0.42, 860.0, np.zeros(3)


def rank_delay(k: float) -> float:
    return k * .09


def _quad(buf: np.ndarray, uv, size, aspect, col_bright):
    """向 buf（6×15）写一个 billboard quad；corner 0..1 两三角（pos 已由调用方写入）"""
    C = ((0, 0), (1, 0), (1, 1), (0, 0), (1, 1), (0, 1))
    for q, (cx, cy) in enumerate(C):
        buf[q, 3:5] = (cx, cy)
        buf[q, 5:9] = uv
        buf[q, 9] = size
        buf[q, 10] = aspect
        buf[q, 11:14] = col_bright[:3]
        buf[q, 14] = col_bright[3]


def _qv(v) -> QVector3D:
    return QVector3D(*map(float, v))


def _m2n(m: QMatrix4x4) -> np.ndarray:
    d = m.data()
    return np.array(d).reshape(4, 4)


class Win(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("MEMFIELD // 记忆场 3D")
        self.resize(1280, 800)
        self.gl = FieldGL()
        wrap = QWidget()
        lay = QVBoxLayout(wrap)
        lay.setContentsMargins(QMargins(0, 0, 0, 0))
        lay.addWidget(self.gl)
        bar = QHBoxLayout()
        self.b_mode = QPushButton("模式: recall")
        self.b_mode.clicked.connect(self.toggle_mode)
        b_fire = QPushButton("随机点火")
        b_fire.clicked.connect(self.random_fire)
        self.b_rot = QPushButton("旋转:开")
        self.b_rot.setCheckable(True)
        self.b_rot.setChecked(True)
        def _tog_rot(on):
            self.gl.auto_rot = on
            self.b_rot.setText("旋转:开" if on else "旋转:停")
        self.b_rot.toggled.connect(_tog_rot)
        b_cam = QPushButton("重置视角")
        b_cam.clicked.connect(self.gl.reset_cam)
        b_rel = QPushButton("重载数据")
        b_rel.clicked.connect(self.gl.reload)
        self.stats = QLabel("atoms 0 · edges 0")
        self.stats.setStyleSheet("color:#6ff2ff;font-size:12px;")
        for w in (self.b_mode, b_fire, self.b_rot, b_cam, b_rel, self.stats):
            bar.addWidget(w)
        bar.addStretch()
        self.s_dec = QSlider(Qt.Horizontal)
        self.s_dec.setRange(0, 1825)
        self.s_dec.setMaximumWidth(240)
        self.l_dec = QLabel("t = 0 天")
        self.l_dec.setStyleSheet("color:#4d90ad;font-size:12px;")
        self.s_dec.valueChanged.connect(self.set_days)
        bar.addWidget(self.l_dec); bar.addWidget(self.s_dec)
        lay.addLayout(bar)
        self.setCentralWidget(wrap)
        self.card = QLabel(self)
        self.card.setStyleSheet(
            "color:#c8f2ff;background:rgba(6,22,36,220);border:1px solid #1a6a86;"
            "border-radius:6px;font-size:11px;padding:10px;")
        self.card.adjustSize()
        self.gl.on_pick = self.show_card

    def toggle_mode(self):
        self.gl.mode = "create" if self.gl.mode == "recall" else "recall"
        self.b_mode.setText(f"模式: {self.gl.mode}")

    def random_fire(self):
        if self.gl.nodes:
            self.gl.fire(self.gl.nodes[np.random.randint(len(self.gl.nodes))])

    def set_days(self, v):
        self.gl.days = v
        live = sum(1 for n in self.gl.nodes if decay_S(n.strength, v) >= STRENGTH_FLOOR)
        self.l_dec.setText(f"t = {v} 天 存活 {live}/{len(self.gl.nodes)}")

    def show_card(self, nd: Node):
        import datetime
        when = datetime.datetime.fromtimestamp(nd.when).strftime("%m-%d %H:%M") if nd.when else "-"
        rels = []
        byid = {n.aid: n for n in self.gl.nodes}
        cnt = 0
        for e in self.gl.fld.edges.values():
            other = e.dst if e.src == nd.aid else (e.src if e.dst == nd.aid else None)
            if other is None or cnt >= 6:
                continue
            o = byid.get(other)
            if o:
                cnt += 1
                rels.append(f"<span style='color:{'#3fd8ff' if e.etype=='structural' else '#3dffa2' if e.etype=='coactive' else '#ff6ad5'}'>"
                            f"{e.etype} {e.w['confidence']:.2f}</span> {o.label}")
        self.card.setText(
            f"<b style='color:#6ff2ff;font-size:14px'>#{nd.aid} {nd.label}</b><br>"
            f"<span style='color:#4d90ad'>{nd.who or 'agent'} · {when} · deg {nd.deg} · "
            f"strength {decay_S(nd.strength, self.gl.days):.3f} · n_rein {nd.n_rein}</span><br>"
            + "<br>".join(rels) +
            f"<br><br><span style='color:#4d90ad'>{nd.what[:180]}</span>")
        self.card.adjustSize()
        self.card.move(self.width() - self.card.width() - 24, self.height() - self.card.height() - 60)
        self.card.show()


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    win = Win()
    win.show()
    win.gl.on_stats = lambda a, e, act=0.0: win.stats.setText(
        f"atoms {a} · edges {e} · 激活 {act:.2f} · 模式 {win.gl.mode}")
    QTimer(win, interval=5000, timeout=win.gl.reload).start()
    if "--shot" in sys.argv:      # 自证渲染：3s 后抓帧存盘退出
        def _shot():
            win.gl.grabFramebuffer().save("/tmp/gui_shot.png")
            app.quit()
        QTimer.singleShot(3000, _shot)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
