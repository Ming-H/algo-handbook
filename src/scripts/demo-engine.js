/* ============================================================
   交互演示引擎 —— 移植自《算法图鉴》步进演示 / 视角切换系统
   零依赖 ESM；所有查询作用域化到 root，一页可挂多个演示互不冲突。

   DOM 契约（root 内部）：
     [data-prev] [data-next] [data-play]   控件按钮
     [data-dots]                             引擎按 steps 数量生成圆点
     [data-vars] > [data-k] > b              变量面板（值写入 <b>，变化加 .changed）
     [data-note]                             解说条（idle 文案取自初始 textContent）
   steps: [{ vars: { key: value }, note: '含 <b> 的 html' }]
            vars 未写的键继承上一步的值；显式 null 清空为「—」
   paint(step | null, k)                    自定义 SVG 高亮；k = -1 表示复位
   ============================================================ */

function createPlayer(root, { steps, paint, labels, interval, initial = -1 }) {
  const $ = (sel) => root.querySelector(sel);
  const prev = $('[data-prev]');
  const next = $('[data-next]');
  const play = $('[data-play]');
  const note = $('[data-note]');
  const dotsBox = $('[data-dots]');

  const varEls = {};
  root.querySelectorAll('[data-vars] [data-k]').forEach((box) => {
    varEls[box.dataset.k] = box.querySelector('b') || box;
  });
  const noteIdle = note ? note.textContent : '';

  const dots = [];
  if (dotsBox) {
    steps.forEach((_, i) => {
      const d = document.createElement('button');
      d.type = 'button';
      d.className = 'dot';
      d.setAttribute('aria-label', `${labels.unit} ${i + 1}`);
      d.addEventListener('click', () => { stop(); render(i); });
      dotsBox.appendChild(d);
      dots.push(d);
    });
  }

  let cur = -1;
  let timer = null;

  // 变量状态继承：某步未写的键沿用上一步的值（显式 null 才清空为「—」）——
  // 演示数据只需写「这一步变了什么」，避免每步重复填写
  function mergedVars(k) {
    const out = {};
    for (let i = 0; i <= k; i++) Object.assign(out, steps[i].vars);
    return out;
  }

  function render(k) {
    cur = Math.max(-1, Math.min(k, steps.length - 1));
    const prevVars = cur > 0 ? mergedVars(cur - 1) : {};

    dots.forEach((d, i) => d.classList.toggle('on', i <= cur));

    if (cur >= 0) {
      const vars = mergedVars(cur);
      Object.keys(varEls).forEach((key) => {
        const v = vars[key];
        const el = varEls[key];
        if (el) el.textContent = v === undefined || v === null ? '—' : v;
        const box = el && el.closest('[data-k]');
        if (box) box.classList.toggle('changed', v !== undefined && v !== null && v !== prevVars[key]);
      });
      if (note) note.innerHTML = `${labels.stepLabel} ${cur + 1} / ${steps.length} · ${steps[cur].note}`;
    } else {
      Object.keys(varEls).forEach((key) => {
        const el = varEls[key];
        if (el) el.textContent = '—';
        const box = el && el.closest('[data-k]');
        if (box) box.classList.remove('changed');
      });
      if (note) note.textContent = noteIdle;
    }

    if (paint) paint(cur >= 0 ? steps[cur] : null, cur);
    if (prev) prev.disabled = cur <= 0;
    if (next) next.disabled = cur >= steps.length - 1;
  }

  function stop() {
    if (timer) { clearInterval(timer); timer = null; }
    if (play) play.textContent = labels.play;
  }
  function advance() {
    render(cur + 1);
    if (cur >= steps.length - 1) stop();
  }

  if (prev) prev.addEventListener('click', () => { stop(); render(cur - 1); });
  if (next) next.addEventListener('click', () => { stop(); render(cur + 1); });
  if (play) play.addEventListener('click', () => {
    if (timer) { stop(); return; }
    play.textContent = labels.pause;
    if (cur >= steps.length - 1) render(-1);   // 已到末尾：从头播
    advance();
    timer = setInterval(advance, interval);
  });

  // 演示区内 ← / → 单步；拦截冒泡，不与页面滚动冲突
  root.addEventListener('keydown', (e) => {
    if (/INPUT|TEXTAREA|SELECT/.test(e.target.tagName)) return;
    if (e.key === 'ArrowLeft' && cur > 0) { e.preventDefault(); e.stopPropagation(); stop(); render(cur - 1); }
    if (e.key === 'ArrowRight' && cur < steps.length - 1) { e.preventDefault(); e.stopPropagation(); stop(); render(cur + 1); }
  });

  // 系统偏好「减少动效」由 demos.css 关闭过渡；自动播放仍可用
  root.classList.add('on');                    // 反转降级：显示控件 / 启用透镜
  render(initial);                             // 步进：复位态；视角：直接聚焦第一视角（否则全暗）
}

/* 步进演示：按顺序逐个点亮 */
export function createStepper(root, opts = {}) {
  createPlayer(root, {
    interval: 1500,
    ...opts,
    labels: { unit: '步', stepLabel: '第', play: '自动播放', pause: '暂停', ...(opts.labels || {}) },
  });
}

/* 视角切换：同一张图，多个透镜层轮流聚焦（无 JS / 打印时全部可见）；初始即聚焦第一视角 */
export function createLens(root, opts = {}) {
  createPlayer(root, {
    interval: 2200,
    ...opts,
    initial: 0,
    labels: { unit: '视角', stepLabel: '视角', play: '自动切换', pause: '暂停', ...(opts.labels || {}) },
  });
}

/* 组件 <script> 里挂载用：按 data-demo 选择器找全部实例 */
export function mount(selector, init) {
  document.querySelectorAll(selector).forEach(init);
}
