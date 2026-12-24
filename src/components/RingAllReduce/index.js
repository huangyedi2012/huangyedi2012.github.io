import React, {useEffect, useMemo, useState} from 'react';

const N = 4;
const INIT = [
  [1, 2, 3, 4],
  [2, 3, 4, 5],
  [3, 4, 5, 6],
  [4, 5, 6, 7],
];
const deep = (a) => JSON.parse(JSON.stringify(a));

const FONT = "-apple-system, 'PingFang SC', 'Helvetica Neue', Arial, sans-serif";
function T(x, y, s, o = {}) {
  const {size = 11, weight, fill = '#1a1a1a', anchor} = o;
  return `<text x="${x}" y="${y}" font-family="${FONT}" font-size="${size}"${weight ? ` font-weight="${weight}"` : ''} fill="${fill}"${anchor ? ` text-anchor="${anchor}"` : ''}>${esc(s)}</text>`;
}
function R(x, y, w, h, o = {}) {
  const {fill = '#ffffff', stroke = '#d9dde3', sw = 1.5, rx = 5} = o;
  return `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${rx}" fill="${fill}" stroke="${stroke}" stroke-width="${sw}"/>`;
}
const DEFS = `<defs>
<marker id="ah" markerUnits="userSpaceOnUse" markerWidth="10" markerHeight="8" refX="8" refY="4" orient="auto"><path d="M0,0 L9,4 L0,8 z" fill="#8a94a3"/></marker>
<marker id="aho" markerUnits="userSpaceOnUse" markerWidth="12" markerHeight="10" refX="10" refY="5" orient="auto"><path d="M0,0 L11,5 L0,10 z" fill="#d79b00"/></marker>
<marker id="ahg" markerUnits="userSpaceOnUse" markerWidth="12" markerHeight="10" refX="10" refY="5" orient="auto"><path d="M0,0 L11,5 L0,10 z" fill="#82b366"/></marker>
</defs>`;

// ---------- 模拟：RS 3 步（累加接力）+ AG 3 步（复制接力） ----------
const states = [deep(INIT)];
const steps = [];

let st = deep(INIT);
let acc = []; // 已是完整和的格子（跨步累积）

// 初始帧
steps.push({
  updated: [],
  complete: [],
  notes: [],
  badge: '初始',
  subtitle: '初始状态：每卡持有自己的向量（示意数字），切成 4 块',
  arrow: '#8a94a3',
  anno: '块 k 的完整和 = 4 张卡块 k 之和。点「下一步」或「▶ 自动播放」开始。',
  edgeLabels: [],
});

// ReduceScatter
const annoRS = [
  'RS 第 1 步：每卡把块 i 发给右邻。例：卡1 的块0 = 1（收自卡0）+ 2（本地）= 3',
  'RS 第 2 步：传的是「两卡部分和」。例：卡2 的块0 = 3（收自卡1）+ 3（本地）= 6',
  'RS 第 3 步：例：卡3 的块0 = 6（收自卡2）+ 4（本地）= 10 —— 块 0 的完整和',
];
for (let t = 0; t < N - 1; t++) {
  const ns = deep(st);
  const updated = [];
  const notes = [];
  const sends = [];
  for (let i = 0; i < N; i++) {
    const chunk = (((i - 1 - t) % N) + N) % N;
    const from = (i - 1 + N) % N;
    const recvVal = st[from][chunk];
    const oldVal = st[i][chunk];
    ns[i][chunk] = oldVal + recvVal;
    updated.push([i, chunk]);
    notes.push([i, chunk, `= ${oldVal} + ${recvVal}`]);
    sends.push({from, chunk, recvVal});
  }
  st = ns;
  states.push(deep(st));
  steps.push({
    updated,
    complete: [],
    notes,
    badge: `RS ${t + 1}/3`,
    subtitle: `阶段一 ReduceScatter：第 ${t + 1} / 3 步——每卡发 1 块给右邻，收到后与本地累加`,
    arrow: '#d79b00',
    anno: annoRS[t],
    edgeLabels: sends.map((s) => `发块 ${s.chunk}（${s.recvVal}）`),
  });
}

// RS 完成
const rsComplete = [0, 1, 2, 3].map((i) => [i, (i + 1) % N]);
steps.push({
  updated: [],
  complete: rsComplete,
  notes: [],
  badge: 'RS 完成',
  subtitle: 'ReduceScatter 完成：每卡各攒出 1 块的完整和（绿格）——分布在 4 张卡上',
  arrow: '#8a94a3',
  anno: '4 个块的完整和分散在 4 张卡上：每卡各拥有 1 块。',
  edgeLabels: [],
});
acc = rsComplete.slice();

// AllGather
const annoAG = [
  'AG 第 1 步：发的是完整和，右邻只复制不累加。例：卡1 的块1 = 14（收自卡0）',
  'AG 第 2 步：例：卡2 的块1 = 14（收自卡1）——绿格 = 完整和',
  'AG 第 3 步：例：卡3 的块1 = 14（收自卡2）——每卡凑齐全部 4 块',
];
for (let g = 0; g < N - 1; g++) {
  const ns = deep(st);
  const updated = [];
  const notes = [];
  const sends = [];
  for (let i = 0; i < N; i++) {
    const chunk = (((i + 1 - g) % N) + N) % N;
    const from = (i - 1 + N) % N;
    const recvVal = st[from][chunk];
    ns[i][chunk] = recvVal;
    updated.push([i, chunk]);
    notes.push([i, chunk, `收到 ${recvVal}`]);
    acc.push([i, chunk]);
    sends.push({from, chunk, recvVal});
  }
  st = ns;
  states.push(deep(st));
  steps.push({
    updated,
    complete: acc.slice(),
    notes,
    badge: `AG ${g + 1}/3`,
    subtitle: `阶段二 AllGather：第 ${g + 1} / 3 步——发的是完整和，右邻复制（不再累加）`,
    arrow: '#82b366',
    anno: annoAG[g],
    edgeLabels: sends.map((s) => `发完整块 ${s.chunk}（${s.recvVal}）`),
  });
}

// 最终
const allCells = [];
for (let i = 0; i < N; i++) for (let k = 0; k < N; k++) allCells.push([i, k]);
steps.push({
  updated: [],
  complete: allCells,
  notes: [],
  badge: '完成',
  subtitle: 'AllGather 完成：每卡都拿到完整和 [10, 14, 18, 22]',
  arrow: '#8a94a3',
  anno: '每卡 = [10, 14, 18, 22]。总步数 2(N−1) = 6，每卡收发 ≈ 2V',
  edgeLabels: [],
});

const TOTAL = steps.length;
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

function cellStyle(step, i, k) {
  const key = i + ':' + k;
  if (step.complete.some((c) => c[0] === i && c[1] === k)) {
    return {fill: '#d5e8d4', stroke: '#82b366', sw: 2};
  }
  if (step.updated.some((c) => c[0] === i && c[1] === k)) {
    return {fill: '#ffe6cc', stroke: '#d79b00', sw: 2};
  }
  return {fill: '#f1f4f8', stroke: '#d9dde3', sw: 1.2};
}

function frameSvg(idx) {
  const s = steps[idx];
  // RS 完成帧（idx 4）复用 RS 第 3 步后的状态；最终帧（idx 8）复用 AG 第 3 步后的状态
  const state = states[idx <= 3 ? idx : Math.min(idx - 1, states.length - 1)];
  const p = [];
  p.push('<rect x="0" y="0" width="1000" height="628" fill="#ffffff"/>');
  p.push(T(30, 32, 'Ring AllReduce：把数据切成 4 块，沿环接力（N = 4）', {size: 17, weight: 700}));
  p.push(T(30, 54, s.subtitle, {size: 13.5, fill: '#555555'}));
  p.push(T(970, 32, s.badge, {size: 11, weight: 700, fill: '#3b82f6', anchor: 'end'}));

  const boxes = [
    [140, 100],
    [560, 100],
    [560, 350],
    [140, 350],
  ];
  boxes.forEach(([bx, by], i) => {
    p.push(R(bx, by, 300, 170, {fill: '#fbfcfd', stroke: '#d9dde3', rx: 10, sw: 1.5}));
    p.push(T(bx + 20, by + 28, `GPU ${i}`, {size: 13, weight: 700}));
    for (let k = 0; k < N; k++) {
      const cx = bx + 14 + k * 70;
      const cy = by + 50;
      const c = cellStyle(s, i, k);
      p.push(R(cx, cy, 62, 56, {fill: c.fill, stroke: c.stroke, rx: 5, sw: c.sw}));
      p.push(T(cx + 31, cy + 15, `块 ${k}`, {size: 8.5, fill: '#777777', anchor: 'middle'}));
      p.push(T(cx + 31, cy + 36, String(state[i][k]), {size: 12.5, weight: 700, anchor: 'middle'}));
      const note = s.notes.find((n) => n[0] === i && n[1] === k);
      if (note) {
        p.push(T(cx + 31, cy + 51, note[2], {size: 7.5, fill: '#b46504', anchor: 'middle'}));
      }
    }
  });

  // 环箭头（顺时针 0→1→2→3→0）
  const act = s.arrow !== '#8a94a3';
  const mc = s.arrow === '#d79b00' ? 'aho' : s.arrow === '#82b366' ? 'ahg' : '';
  const mk = s.edgeLabels.length ? ` marker-end="url(#${mc || 'ah'})"` : '';
  p.push(`<line x1="448" y1="185" x2="548" y2="185" stroke="${s.arrow}" stroke-width="${act ? 4 : 2}"${mk}/>`);
  p.push(`<line x1="710" y1="276" x2="710" y2="344" stroke="${s.arrow}" stroke-width="${act ? 4 : 2}"${mk}/>`);
  p.push(`<line x1="552" y1="435" x2="448" y2="435" stroke="${s.arrow}" stroke-width="${act ? 4 : 2}"${mk}/>`);
  p.push(`<line x1="280" y1="344" x2="280" y2="276" stroke="${s.arrow}" stroke-width="${act ? 4 : 2}"${mk}/>`);
  if (s.edgeLabels.length) {
    const lbl = [
      [497, 172, 'middle'],
      [724, 314, 'start'],
      [500, 455, 'middle'],
      [264, 314, 'end'],
    ];
    lbl.forEach(([x, y, a], i) => p.push(T(x, y, s.edgeLabels[i], {size: 9.5, weight: 700, fill: '#b46504', anchor: a})));
  }

  // 当前步说明
  p.push(T(30, 556, s.anno, {size: 11, fill: '#333333'}));
  // 图例
  const lg = (x, fill, stroke, txt) => {
    p.push(R(x, 578, 14, 14, {fill, stroke, rx: 3, sw: 1.2}));
    p.push(T(x + 22, 589, txt, {size: 10, fill: '#555555'}));
  };
  lg(30, '#f1f4f8', '#d9dde3', '部分和（尚未完成）');
  lg(206, '#ffe6cc', '#d79b00', '本步更新 / 收到');
  lg(366, '#d5e8d4', '#82b366', '完整和');
  p.push(T(30, 618, '每卡只与右邻通信（一收一发）——总步数 2(N−1) = 6，每卡收发 ≈ 2V', {size: 10.5, fill: '#777777'}));

  return `<svg class="ring-allreduce-demo" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 628" role="img" aria-label="Ring AllReduce 逐步演示（N=4）：数据切成 4 块沿环接力，ReduceScatter 3 步累加、AllGather 3 步复制，共 ${TOTAL} 帧">${DEFS}${p.join('\n')}</svg>`;
}

const BTN = {cursor: 'pointer'};
export default function RingAllReduce() {
  const [step, setStep] = useState(0);
  const [playing, setPlaying] = useState(false);

  useEffect(() => {
    if (!playing) return undefined;
    const id = setTimeout(() => {
      setStep((s) => {
        if (s >= TOTAL - 1) {
          setPlaying(false);
          return s;
        }
        return s + 1;
      });
    }, 1600);
    return () => clearTimeout(id);
  }, [playing, step]);

  const prev = () => {
    setPlaying(false);
    setStep((s) => Math.max(0, s - 1));
  };
  const next = () => {
    setPlaying(false);
    setStep((s) => Math.min(TOTAL - 1, s + 1));
  };
  const togglePlay = () => {
    if (!playing && step >= TOTAL - 1) setStep(0);
    setPlaying((x) => !x);
  };
  const reset = () => {
    setPlaying(false);
    setStep(0);
  };

  const svg = useMemo(() => frameSvg(step), [step]);
  const s = steps[step];

  return (
    <div style={{margin: '1rem 0'}}>
      <div
        style={{maxWidth: 920}}
        dangerouslySetInnerHTML={{
          __html: `<div style="color:#555555">${svg}</div>`,
        }}
      />
      <div style={{display: 'flex', gap: '0.5rem', flexWrap: 'wrap', alignItems: 'center', margin: '0.6rem 0 0.2rem'}}>
        <button type="button" className="button button--sm button--secondary" style={BTN} onClick={prev} disabled={step === 0}>
          ◀ 上一步
        </button>
        <button type="button" className="button button--sm button--primary" style={BTN} onClick={next} disabled={step === TOTAL - 1}>
          下一步 ▶
        </button>
        <button type="button" className="button button--sm button--primary" style={BTN} onClick={togglePlay}>
          {playing ? '⏸ 暂停' : '▶ 自动播放'}
        </button>
        <button type="button" className="button button--sm button--secondary" style={BTN} onClick={reset}>
          ⟲ 重置
        </button>
        <span style={{marginLeft: 'auto', fontSize: '0.9rem', color: 'var(--ifm-color-emphasis-700)'}}>
          {s.badge} · 第 {step + 1} / {TOTAL} 帧
        </span>
      </div>
      <p style={{fontSize: '0.95rem', margin: '0.4rem 0 0'}} aria-live="polite">
        {s.anno}
      </p>
    </div>
  );
}
