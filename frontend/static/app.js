const $ = (id) => document.getElementById(id);

let config = null;
let lastResult = null;

const groupOrder = ['quality', 'reliability', 'context', 'practicality', 'ops'];
const groupShort = {
  quality: 'Качество',
  reliability: 'Надёжность',
  context: 'Контекст',
  practicality: 'Практичность',
  ops: 'Скорость'
};

function fmt(value, digits = 2) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return '—';
  return Number(value).toFixed(digits);
}

function escapeHtml(text) {
  return String(text ?? '')
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#039;');
}

function downloadFile(filename, text, type = 'text/plain;charset=utf-8') {
  const blob = new Blob([text], { type });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

function setMessage(text, kind = '') {
  const el = $('message');
  el.textContent = text || '';
  el.className = `message ${kind}`.trim();
}

async function fetchJson(url, options) {
  const res = await fetch(url, options);
  const contentType = res.headers.get('content-type') || '';
  const body = contentType.includes('application/json') ? await res.json() : await res.text();
  if (!res.ok) {
    const detail = body?.detail || body?.error || body || `HTTP ${res.status}`;
    throw new Error(detail);
  }
  return body;
}

async function loadConfig() {
  config = await fetchJson('/api/models/config');
  const profile = $('profile');
  profile.innerHTML = Object.entries(config.profiles).map(([id, p]) =>
    `<option value="${escapeHtml(id)}" ${id === config.default_profile ? 'selected' : ''}>${escapeHtml(p.title)}</option>`
  ).join('');
  $('maxTokens').value = config.default_max_tokens || 220;
  $('temperature').value = config.default_temperature ?? 0.2;
}

async function refreshStatus() {
  try {
    const status = await fetchJson('/api/models/status');
    const installedCount = status.rows.filter(r => r.installed).length;
    const rows = status.rows.map(r => {
      const cls = r.installed ? 'stat-ok' : 'stat-bad';
      const val = r.installed ? 'готова' : 'скачивается';
      return `<div class="stat-card"><div class="stat-label">${escapeHtml(r.name)}</div><div class="stat-value ${cls}">${val}</div><div class="stat-hint">Локальная лёгкость: ${fmt(r.local_cost_score, 1)}/10</div></div>`;
    }).join('');
    $('statusGrid').innerHTML = `
      <div class="stat-card"><div class="stat-label">Ollama</div><div class="stat-value ${installedCount ? 'stat-ok' : 'stat-bad'}">${installedCount}/${status.rows.length}</div><div class="stat-hint">скачанные модели</div></div>
      ${rows}
    `;
  } catch (err) {
    $('statusGrid').innerHTML = `
      <div class="stat-card"><div class="stat-label">Ollama</div><div class="stat-value stat-bad">нет связи</div><div class="stat-hint">${escapeHtml(err.message)}</div></div>
      <div class="stat-card"><div class="stat-label">Действие</div><div class="stat-value">ждать</div><div class="stat-hint">model-puller ещё может скачивать модели</div></div>
      <div class="stat-card"><div class="stat-label">UI</div><div class="stat-value stat-ok">готов</div><div class="stat-hint">без npm install</div></div>
      <div class="stat-card"><div class="stat-label">API</div><div class="stat-value">/docs</div><div class="stat-hint">порт 8000</div></div>`;
  }
}

function renderWinner(data) {
  const winner = data.results?.[0];
  if (!winner) return;
  const delta = data.results?.[1] ? winner.total_score - data.results[1].total_score : 0;
  $('winnerPanel').innerHTML = `
    <div class="section-head compact">
      <span class="pill">02</span>
      <div>
        <h2>Итоговый выбор</h2>
        <p>Профиль: ${escapeHtml(data.profile_title)} · моделей: ${data.meta.models_count}</p>
      </div>
    </div>
    <div class="winner-card">
      <div>
        <div class="winner-name">${escapeHtml(winner.model)}</div>
        <div class="badges">${(winner.badges || []).map(b => `<span class="badge">${escapeHtml(b)}</span>`).join('')}</div>
        <ul class="explain-list">
          ${(data.explanation || []).map(x => `<li>${escapeHtml(x)}</li>`).join('')}
        </ul>
      </div>
      <div>
        <div class="stat-label">Интегральный рейтинг</div>
        <div class="winner-score">${fmt(winner.total_score, 2)}</div>
        <div class="stat-hint">Отрыв от 2 места: ${fmt(delta, 2)}</div>
        <div class="stat-hint">Штраф: ${fmt(winner.penalty, 2)}</div>
      </div>
    </div>`;
}

function renderLeaderboard(data) {
  const tbody = $('leaderboard').querySelector('tbody');
  tbody.innerHTML = data.results.map(r => `
    <tr>
      <td class="rank">${r.rank}</td>
      <td><strong>${escapeHtml(r.model)}</strong></td>
      <td class="score">${fmt(r.total_score, 2)}</td>
      <td>${fmt(r.group_scores.quality, 2)}</td>
      <td>${fmt(r.group_scores.reliability, 2)}</td>
      <td>${fmt(r.group_scores.context, 2)}</td>
      <td>${fmt(r.group_scores.practicality, 2)}</td>
      <td>${fmt(r.group_scores.ops, 2)}</td>
      <td>${fmt(r.latency_ms, 0)} мс</td>
      <td>${(r.badges || []).map(b => `<span class="badge">${escapeHtml(b)}</span>`).join(' ')}</td>
    </tr>`).join('');
}

function renderRadar(data) {
  const winner = data.results?.[0];
  if (!winner) return;
  const size = 320;
  const cx = 160, cy = 160;
  const maxR = 105;
  const groups = groupOrder;
  const angle = (i) => (-Math.PI / 2) + (i * 2 * Math.PI / groups.length);
  const point = (score, i) => {
    const r = maxR * (score / 10);
    return [cx + Math.cos(angle(i)) * r, cy + Math.sin(angle(i)) * r];
  };
  const grid = [2, 4, 6, 8, 10].map(level => {
    const pts = groups.map((_, i) => point(level, i).join(',')).join(' ');
    return `<polygon class="radar-grid" points="${pts}" />`;
  }).join('');
  const axes = groups.map((g, i) => {
    const [x, y] = point(10, i);
    const [lx, ly] = point(12.1, i);
    return `<line x1="${cx}" y1="${cy}" x2="${x}" y2="${y}" stroke="rgba(255,255,255,.12)"/><text class="radar-label" x="${lx}" y="${ly}" text-anchor="middle">${groupShort[g]}</text>`;
  }).join('');
  const shape = groups.map((g, i) => point(winner.group_scores[g] || 0, i).join(',')).join(' ');
  const points = groups.map((g, i) => {
    const [x, y] = point(winner.group_scores[g] || 0, i);
    return `<circle class="radar-point" cx="${x}" cy="${y}" r="4"/>`;
  }).join('');
  $('radarChart').innerHTML = `<svg width="${size}" height="${size}" viewBox="0 0 ${size} ${size}" role="img" aria-label="Радар групп критериев"><g>${grid}${axes}<polygon class="radar-shape" points="${shape}"/>${points}</g></svg>`;
}

function renderContrib(data) {
  const winner = data.results?.[0];
  if (!winner) return;
  const items = Object.entries(winner.contributions || {})
    .sort((a, b) => b[1] - a[1])
    .slice(0, 10);
  const max = Math.max(...items.map(x => x[1]), 0.001);
  const titles = Object.fromEntries((data.criteria || []).map(c => [c.id, c.title]));
  $('contribChart').innerHTML = items.map(([id, value]) => `
    <div class="bar-row">
      <div class="bar-label" title="${escapeHtml(titles[id] || id)}">${escapeHtml(titles[id] || id)}</div>
      <div class="bar-track"><div class="bar-fill" style="width:${Math.max(3, value / max * 100)}%"></div></div>
      <div class="bar-value">${fmt(value, 2)}</div>
    </div>`).join('');
}

function renderHeatmap(data) {
  const criteria = (data.criteria || []).slice(0, 20);
  const heat = $('heatmap');
  heat.style.setProperty('--cols', criteria.length);
  const header = `<div class="heat-row"><div class="heat-head">Модель</div>${criteria.map(c => `<div class="heat-criterion" title="${escapeHtml(c.title)}">${escapeHtml(c.title)}</div>`).join('')}</div>`;
  const rows = data.results.map(r => `
    <div class="heat-row">
      <div class="heat-model">${escapeHtml(r.model)}</div>
      ${criteria.map(c => {
        const score = r.scores[c.id] ?? 0;
        const alpha = 0.10 + (score / 10) * 0.72;
        return `<div class="heat-cell" style="--alpha:${alpha.toFixed(3)}" title="${escapeHtml(c.title)}: ${fmt(score, 2)}">${fmt(score, 1)}</div>`;
      }).join('')}
    </div>`).join('');
  heat.innerHTML = header + rows;
}

function renderAnswers(data) {
  $('answers').innerHTML = data.results.map(r => `
    <article class="answer-card">
      <div class="answer-head">
        <div>
          <div class="answer-title">#${r.rank} ${escapeHtml(r.model)}</div>
          <div class="stat-hint">Итог: ${fmt(r.total_score, 2)} · latency: ${fmt(r.latency_ms, 0)} мс · tps: ${fmt(r.tokens_per_second, 2)}</div>
        </div>
        <span class="badge">${fmt(r.penalty, 2)} штраф</span>
      </div>
      <div class="answer-text">${escapeHtml(r.answer || 'Пустой ответ')}</div>
    </article>`).join('');
}

async function runEvaluation() {
  setMessage('Запускаю 4 локальные модели. На CPU это может занять несколько минут…');
  $('evaluateBtn').disabled = true;
  try {
    const constraints = $('constraints').value.split('\n').map(x => x.trim()).filter(Boolean);
    const payload = {
      prompt: $('prompt').value.trim(),
      profile: $('profile').value,
      constraints,
      reference_answer: $('reference').value.trim() || null,
      run_robustness: $('runRobustness').checked,
      max_tokens: Number($('maxTokens').value || 220),
      temperature: Number($('temperature').value || 0.2)
    };
    const data = await fetchJson('/api/evaluate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    lastResult = data;
    renderWinner(data);
    renderLeaderboard(data);
    renderRadar(data);
    renderContrib(data);
    renderHeatmap(data);
    renderAnswers(data);
    $('downloadMd').disabled = false;
    $('downloadCsv').disabled = false;
    setMessage(`Готово. Победитель: ${data.winner}`, 'ok');
  } catch (err) {
    setMessage(`Ошибка: ${err.message}`, 'error');
  } finally {
    $('evaluateBtn').disabled = false;
  }
}

function buildMarkdownReport(data) {
  const lines = [];
  lines.push('# Отчёт комплексной оценки локальных LLM');
  lines.push('');
  lines.push(`Профиль: **${data.profile_title}**`);
  lines.push(`Победитель: **${data.winner}**`);
  lines.push('');
  lines.push('## Рейтинг');
  lines.push('| Место | Модель | Итог | Качество | Надёжность | Контекст | Практичность | Скорость |');
  lines.push('|---:|---|---:|---:|---:|---:|---:|---:|');
  data.results.forEach(r => {
    lines.push(`| ${r.rank} | ${r.model} | ${fmt(r.total_score, 2)} | ${fmt(r.group_scores.quality, 2)} | ${fmt(r.group_scores.reliability, 2)} | ${fmt(r.group_scores.context, 2)} | ${fmt(r.group_scores.practicality, 2)} | ${fmt(r.group_scores.ops, 2)} |`);
  });
  lines.push('');
  lines.push('## Почему победила модель');
  (data.explanation || []).forEach(x => lines.push(`- ${x}`));
  lines.push('');
  lines.push('## Ограничения эксперимента');
  lines.push('- Метрики являются эвристической оценкой и должны подтверждаться экспертной разметкой для промышленного использования.');
  lines.push('- Локальная скорость зависит от CPU/GPU, памяти, версии Ollama и загруженности хоста.');
  return lines.join('\n');
}

function buildCsv(data) {
  const criteria = data.criteria || [];
  const header = ['rank','model','total_score','penalty','latency_ms','tokens_per_second',...criteria.map(c => c.id)];
  const rows = [header.join(',')];
  data.results.forEach(r => {
    const row = [r.rank, r.model, r.total_score, r.penalty, r.latency_ms, r.tokens_per_second ?? '', ...criteria.map(c => r.scores[c.id] ?? '')];
    rows.push(row.map(x => `"${String(x).replaceAll('"', '""')}"`).join(','));
  });
  return rows.join('\n');
}

async function init() {
  try {
    await loadConfig();
  } catch (err) {
    setMessage(`Не удалось загрузить конфиг API: ${err.message}`, 'error');
  }
  await refreshStatus();
  $('refreshBtn').addEventListener('click', refreshStatus);
  $('evaluateBtn').addEventListener('click', runEvaluation);
  $('downloadMd').addEventListener('click', () => lastResult && downloadFile('llm-evaluation-report.md', buildMarkdownReport(lastResult), 'text/markdown;charset=utf-8'));
  $('downloadCsv').addEventListener('click', () => lastResult && downloadFile('llm-evaluation-metrics.csv', buildCsv(lastResult), 'text/csv;charset=utf-8'));
}

init();
