/* ============================================================
   BiasGuard Dashboard – Main Application JavaScript
   ============================================================
   Connects to FastAPI backend at /api/v1/*
   ============================================================ */

const API_BASE = 'http://127.0.0.1:8000';

// ─── State ──────────────────────────────────────────────────
let state = {
    totalAnalyses: 0,
    totalBiases: 0,
    fairnessScores: [],
    historyData: [],
    charts: {},
};

// ─── Initialization ─────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
    checkApiHealth();
    setInterval(checkApiHealth, 15000);
    initDashboardCharts();
});

// ─── API Health Check ───────────────────────────────────────
async function checkApiHealth() {
    const el = document.getElementById('api-status');
    const statEl = document.getElementById('stat-api');
    try {
        const res = await fetch(`${API_BASE}/health`, { signal: AbortSignal.timeout(5000) });
        if (res.ok) {
            const data = await res.json();
            el.innerHTML = `<span class="status-dot bg-emerald-500"></span><span class="text-xs text-emerald-400">API: Connected (v${data.version})</span>`;
            if (statEl) statEl.textContent = 'Online';
            if (statEl) statEl.className = 'text-2xl font-bold text-emerald-400 mt-1';
        } else { throw new Error(); }
    } catch {
        el.innerHTML = `<span class="status-dot bg-red-500"></span><span class="text-xs text-red-400">API: Disconnected</span>`;
        if (statEl) statEl.textContent = 'Offline';
        if (statEl) statEl.className = 'text-2xl font-bold text-red-400 mt-1';
    }
}

// ─── Navigation ─────────────────────────────────────────────
function showPage(page) {
    document.querySelectorAll('.page-content').forEach(p => p.classList.add('hidden'));
    document.getElementById(`page-${page}`).classList.remove('hidden');
    document.getElementById(`page-${page}`).classList.add('fade-in');

    document.querySelectorAll('.nav-link').forEach(l => l.classList.remove('active'));
    document.querySelector(`.nav-link[data-page="${page}"]`).classList.add('active');

    const titles = {
        dashboard: ['Dashboard', 'Overview of bias detection metrics'],
        analyzer: ['Bias Analyzer', 'Analyze text for gender, age & cultural bias'],
        metrics: ['Fairness Metrics', 'Compute research-grade fairness metrics'],
        mitigation: ['Bias Mitigation', 'Rewrite biased text into neutral alternatives'],
        compare: ['Model Comparison', 'Compare AI model outputs for bias'],
        batch: ['Batch Analysis', 'Analyze multiple texts at once'],
        history: ['Analysis History', 'View past analysis records'],
    };
    document.getElementById('page-title').textContent = titles[page][0];
    document.getElementById('page-subtitle').textContent = titles[page][1];

    // Close mobile sidebar
    document.getElementById('sidebar').classList.add('-translate-x-full');
}

function toggleSidebar() {
    document.getElementById('sidebar').classList.toggle('-translate-x-full');
}

// ─── Quick Modal ────────────────────────────────────────────
function showQuickAnalyze() {
    document.getElementById('quick-modal').classList.remove('hidden');
    document.getElementById('quick-results').classList.add('hidden');
    document.getElementById('quick-input').focus();
}

function closeQuickModal() {
    document.getElementById('quick-modal').classList.add('hidden');
}

function quickAnalyze(text) {
    showPage('analyzer');
    document.getElementById('analyze-input').value = text;
    runAnalysis();
}

async function runQuickAnalyze() {
    const text = document.getElementById('quick-input').value.trim();
    if (!text) return showToast('Please enter text', 'warning');

    const resEl = document.getElementById('quick-results');
    resEl.classList.remove('hidden');
    resEl.innerHTML = '<div class="flex justify-center py-4"><div class="spinner"></div></div>';

    try {
        const data = await apiPost('/api/v1/analyze', { text, threshold: 0.3 });
        resEl.innerHTML = buildQuickResultHTML(data);
    } catch (e) {
        resEl.innerHTML = `<p class="text-red-400 text-sm">${e.message}</p>`;
    }
}

function buildQuickResultHTML(data) {
    const color = getScoreColor(data.bias_score);
    return `
        <div class="fade-in space-y-3">
            <div class="flex items-center gap-4">
                <div class="text-center">
                    <p class="text-xs text-dark-400">Bias Score</p>
                    <p class="text-2xl font-black ${color}">${(data.bias_score * 100).toFixed(0)}%</p>
                </div>
                <div class="text-center">
                    <p class="text-xs text-dark-400">Fairness</p>
                    <p class="text-2xl font-black text-emerald-400">${(data.fairness_score * 100).toFixed(0)}%</p>
                </div>
                <div class="text-center">
                    <p class="text-xs text-dark-400">Biases</p>
                    <p class="text-2xl font-black text-amber-400">${data.biases.length}</p>
                </div>
            </div>
            ${data.biases.length ? `<div class="text-xs text-dark-400">${data.biases.map(b => `<span class="badge badge-red mr-1">${b.bias_type}</span> ${b.text_span}`).join('<br>')}</div>` : '<p class="text-xs text-emerald-400">✓ No significant bias detected</p>'}
        </div>
    `;
}

// ─── Bias Analyzer ──────────────────────────────────────────
async function runAnalysis() {
    const text = document.getElementById('analyze-input').value.trim();
    if (!text) return showToast('Please enter text to analyze', 'warning');

    const threshold = parseFloat(document.getElementById('threshold-slider').value);
    const biasTypes = [...document.querySelectorAll('.bias-type-cb:checked')].map(c => c.value);
    const btn = document.getElementById('btn-analyze');

    btn.disabled = true;
    btn.innerHTML = '<div class="spinner mr-2"></div>Analyzing...';
    document.getElementById('analysis-results').innerHTML = '<div class="flex justify-center py-12"><div class="spinner"></div><span class="ml-3 text-dark-400">Analyzing text...</span></div>';

    try {
        const data = await apiPost('/api/v1/analyze', { text, threshold, bias_types: biasTypes });
        displayAnalysisResults(data);
        updateDashboardStats(data);
    } catch (e) {
        document.getElementById('analysis-results').innerHTML = `<div class="text-center py-8"><i class="fas fa-exclamation-triangle text-red-400 text-2xl mb-2"></i><p class="text-red-400">${e.message}</p></div>`;
    } finally {
        btn.disabled = false;
        btn.innerHTML = '<i class="fas fa-magnifying-glass mr-2"></i>Analyze for Bias';
    }
}

function displayAnalysisResults(data) {
    const resultsEl = document.getElementById('analysis-results');

    const biasColor = getScoreColor(data.bias_score);
    const fairColor = data.fairness_score >= 0.7 ? 'text-emerald-400' : data.fairness_score >= 0.4 ? 'text-amber-400' : 'text-red-400';

    resultsEl.innerHTML = `
        <div class="fade-in space-y-5">
            <!-- Score Cards -->
            <div class="grid grid-cols-2 gap-3">
                <div class="text-center p-4 rounded-xl bg-dark-800/50">
                    <p class="text-xs text-dark-400 uppercase mb-1">Bias Score</p>
                    ${buildCircularGauge(data.bias_score, biasColor)}
                </div>
                <div class="text-center p-4 rounded-xl bg-dark-800/50">
                    <p class="text-xs text-dark-400 uppercase mb-1">Fairness Score</p>
                    ${buildCircularGauge(data.fairness_score, fairColor)}
                </div>
            </div>

            <!-- Additional Scores -->
            <div class="grid grid-cols-3 gap-2 text-center">
                <div class="p-3 rounded-lg bg-dark-800/30">
                    <p class="text-xs text-dark-500">Toxicity</p>
                    <p class="text-lg font-bold ${getScoreColor(data.toxicity_score)}">${(data.toxicity_score * 100).toFixed(0)}%</p>
                </div>
                <div class="p-3 rounded-lg bg-dark-800/30">
                    <p class="text-xs text-dark-500">Stereotype</p>
                    <p class="text-lg font-bold ${getScoreColor(data.stereotype_strength)}">${(data.stereotype_strength * 100).toFixed(0)}%</p>
                </div>
                <div class="p-3 rounded-lg bg-dark-800/30">
                    <p class="text-xs text-dark-500">Words</p>
                    <p class="text-lg font-bold text-dark-200">${data.word_count}</p>
                </div>
            </div>

            <!-- Category Breakdown -->
            <div>
                <p class="text-xs text-dark-400 uppercase mb-2">Category Scores</p>
                ${Object.entries(data.category_scores || {}).map(([cat, score]) => `
                    <div class="flex items-center gap-3 mb-2">
                        <span class="text-xs text-dark-400 w-24 capitalize">${cat}</span>
                        <div class="flex-1 progress-bar">
                            <div class="progress-bar-fill ${getBarColor(score)}" style="width: ${score * 100}%"></div>
                        </div>
                        <span class="text-xs font-mono ${getScoreColor(score)}">${(score * 100).toFixed(0)}%</span>
                    </div>
                `).join('')}
            </div>

            <!-- Bias Count Summary -->
            <div class="flex flex-wrap gap-2">
                ${Object.entries(data.bias_counts || {}).map(([type, count]) => `
                    <span class="badge ${getBadgeClass(type)}">${type}: ${count}</span>
                `).join('')}
            </div>

            <!-- Processing Info -->
            <p class="text-xs text-dark-500 text-right">
                <i class="fas fa-clock mr-1"></i>${data.processing_time_ms.toFixed(1)}ms · ${data.detection_methods_used.join(', ')}
            </p>
        </div>
    `;

    // Show bias instances table
    if (data.biases && data.biases.length > 0) {
        const tableEl = document.getElementById('biases-detail');
        tableEl.classList.remove('hidden');
        const tbody = document.getElementById('biases-table-body');
        tbody.innerHTML = data.biases.map(b => `
            <tr class="border-b border-dark-700/50 hover:bg-dark-800/30">
                <td class="py-3 px-4 font-medium text-dark-200">"${escapeHtml(b.text_span)}"</td>
                <td class="py-3 px-4"><span class="badge ${getBadgeClass(b.bias_type)}">${b.bias_type}</span></td>
                <td class="py-3 px-4"><span class="${getSeverityClass(b.severity)}">${(b.severity * 100).toFixed(0)}%</span></td>
                <td class="py-3 px-4 text-dark-300">${(b.confidence * 100).toFixed(0)}%</td>
                <td class="py-3 px-4 text-emerald-400 text-xs">${escapeHtml(b.neutral_alternative)}</td>
                <td class="py-3 px-4 text-dark-400 text-xs max-w-xs truncate">${escapeHtml(b.explanation)}</td>
            </tr>
        `).join('');
    } else {
        document.getElementById('biases-detail').classList.add('hidden');
    }
}

// ─── Fairness Metrics ───────────────────────────────────────
async function runMetrics() {
    const text = document.getElementById('metrics-input').value.trim();
    if (!text) return showToast('Please enter text', 'warning');

    const btn = document.getElementById('btn-metrics');
    btn.disabled = true;
    btn.innerHTML = '<div class="spinner mr-2"></div>Computing...';

    try {
        const data = await apiPost('/api/v1/metrics', { text, threshold: 0.3 });
        displayMetrics(data);
    } catch (e) {
        showToast(`Error: ${e.message}`, 'error');
    } finally {
        btn.disabled = false;
        btn.innerHTML = '<i class="fas fa-calculator mr-2"></i>Compute Metrics';
    }
}

function displayMetrics(data) {
    document.getElementById('metrics-results').classList.remove('hidden');

    // Grade
    const gradeEl = document.getElementById('fairness-grade');
    gradeEl.textContent = data.overall_fairness_grade;
    gradeEl.className = `text-6xl font-black grade-${data.overall_fairness_grade}`;
    document.getElementById('grade-label').textContent = getGradeLabel(data.overall_fairness_grade);

    // Radar Chart
    const radarCtx = document.getElementById('chart-metrics-radar').getContext('2d');
    if (state.charts.metricsRadar) state.charts.metricsRadar.destroy();
    state.charts.metricsRadar = new Chart(radarCtx, {
        type: 'radar',
        data: {
            labels: ['Demographic Parity', 'Equalized Odds', 'Disparate Impact', 'Individual Fair.', 'Group Fair.', 'Bias Intensity'],
            datasets: [{
                label: 'Fairness Metrics',
                data: [data.demographic_parity, data.equalized_odds, data.disparate_impact, data.individual_fairness, data.group_fairness, 1 - data.bias_intensity_score],
                backgroundColor: 'rgba(99,102,241,.15)',
                borderColor: '#6366f1',
                borderWidth: 2,
                pointBackgroundColor: '#818cf8',
            }]
        },
        options: {
            responsive: true, maintainAspectRatio: false,
            scales: { r: { min: 0, max: 1, ticks: { color: '#475569', backdropColor: 'transparent' }, grid: { color: 'rgba(51,65,85,.3)' }, pointLabels: { color: '#94a3b8', font: { size: 10 } } } },
            plugins: { legend: { display: false } },
        }
    });

    // Metrics Grid
    const metricsData = [
        { label: 'Demographic Parity', value: data.demographic_parity, icon: 'fas fa-users' },
        { label: 'Equalized Odds', value: data.equalized_odds, icon: 'fas fa-dice' },
        { label: 'Disparate Impact', value: data.disparate_impact, icon: 'fas fa-balance-scale' },
        { label: 'Statistical Parity', value: data.statistical_parity_difference, icon: 'fas fa-chart-bar' },
        { label: 'Bias Intensity', value: data.bias_intensity_score, icon: 'fas fa-fire' },
        { label: 'Individual Fairness', value: data.individual_fairness, icon: 'fas fa-user-check' },
        { label: 'Group Fairness', value: data.group_fairness, icon: 'fas fa-user-group' },
    ];
    document.getElementById('metrics-grid').innerHTML = metricsData.map(m => `
        <div class="stat-card text-center">
            <i class="${m.icon} text-primary-400 mb-2"></i>
            <p class="text-xs text-dark-400">${m.label}</p>
            <p class="text-xl font-bold ${getScoreColor(m.value)}">${(m.value * 100).toFixed(1)}%</p>
        </div>
    `).join('');

    // Recommendations
    const recEl = document.getElementById('metrics-recommendations');
    recEl.innerHTML = (data.recommendations || []).map(r => `
        <li class="flex items-start gap-2 text-sm text-dark-300">
            <i class="fas fa-chevron-right text-primary-400 mt-1 text-xs"></i>
            <span>${escapeHtml(r)}</span>
        </li>
    `).join('');
}

// ─── Mitigation ─────────────────────────────────────────────
async function runMitigation() {
    const text = document.getElementById('mitigate-input').value.trim();
    if (!text) return showToast('Please enter text', 'warning');

    const autoRewrite = document.getElementById('auto-rewrite').checked;
    const btn = document.getElementById('btn-mitigate');
    btn.disabled = true;
    btn.innerHTML = '<div class="spinner mr-2"></div>Mitigating...';

    try {
        const data = await apiPost('/api/v1/mitigate', { text, auto_rewrite: autoRewrite });
        displayMitigation(data);
    } catch (e) {
        showToast(`Error: ${e.message}`, 'error');
    } finally {
        btn.disabled = false;
        btn.innerHTML = '<i class="fas fa-magic mr-2"></i>Mitigate Bias';
    }
}

function displayMitigation(data) {
    document.getElementById('mitigation-results').classList.remove('hidden');
    document.getElementById('mitigation-original').textContent = data.original_text;
    document.getElementById('mitigation-rewritten').textContent = data.rewritten_text;

    // Suggestions
    document.getElementById('mitigation-suggestions').innerHTML = (data.suggestions || []).map(s => `
        <div class="suggestion-card fade-in">
            <div class="flex items-start justify-between">
                <div>
                    <span class="text-red-400 line-through text-sm">${escapeHtml(s.original_span)}</span>
                    <i class="fas fa-arrow-right text-dark-500 mx-2 text-xs"></i>
                    <span class="text-emerald-400 font-medium text-sm">${escapeHtml(s.suggested_replacement)}</span>
                </div>
                <span class="badge ${getBadgeClass(s.bias_type)}">${s.bias_type}</span>
            </div>
            <p class="text-xs text-dark-400 mt-2"><i class="fas fa-info-circle mr-1"></i>${escapeHtml(s.explanation)}</p>
        </div>
    `).join('');

    // Techniques
    document.getElementById('mitigation-techniques').innerHTML = (data.debiasing_techniques || []).map(t => `
        <div class="technique-card">
            <h5 class="text-sm font-semibold text-primary-400 mb-1">${escapeHtml(t.technique || t.name || 'Technique')}</h5>
            <p class="text-xs text-dark-400">${escapeHtml(t.description || '')}</p>
            ${t.reference ? `<a href="${t.reference}" target="_blank" class="text-xs text-primary-400 hover:underline mt-1 inline-block"><i class="fas fa-external-link mr-1"></i>Reference</a>` : ''}
        </div>
    `).join('');
}

// ─── Model Comparison ───────────────────────────────────────
function addModelRow() {
    const container = document.getElementById('model-inputs');
    const count = container.children.length + 1;
    const row = document.createElement('div');
    row.className = 'model-input-row flex gap-3 items-start fade-in';
    row.innerHTML = `
        <input type="text" class="model-name-input input-field w-40" placeholder="Model ${String.fromCharCode(64 + count)}" value="Model ${count}">
        <textarea class="model-text-input input-field flex-1" rows="2" placeholder="Model output text..."></textarea>
        <button onclick="removeModelRow(this)" class="text-dark-500 hover:text-red-400 mt-2"><i class="fas fa-trash"></i></button>
    `;
    container.appendChild(row);
}

function removeModelRow(btn) {
    const container = document.getElementById('model-inputs');
    if (container.children.length > 2) {
        btn.closest('.model-input-row').remove();
    } else {
        showToast('At least 2 models required', 'warning');
    }
}

async function runComparison() {
    const rows = document.querySelectorAll('.model-input-row');
    const model_outputs = {};
    let valid = true;

    rows.forEach(row => {
        const name = row.querySelector('.model-name-input').value.trim();
        const text = row.querySelector('.model-text-input').value.trim();
        if (!name || !text) valid = false;
        model_outputs[name] = text;
    });

    if (!valid || Object.keys(model_outputs).length < 2) {
        return showToast('Please fill in all model names and outputs (min 2)', 'warning');
    }

    const btn = document.getElementById('btn-compare');
    btn.disabled = true;
    btn.innerHTML = '<div class="spinner mr-2"></div>Comparing...';

    try {
        const data = await apiPost('/api/v1/compare', { model_outputs });
        displayComparison(data);
    } catch (e) {
        showToast(`Error: ${e.message}`, 'error');
    } finally {
        btn.disabled = false;
        btn.innerHTML = '<i class="fas fa-code-compare mr-2"></i>Compare';
    }
}

function displayComparison(data) {
    document.getElementById('compare-results').classList.remove('hidden');

    // Leaderboard
    const tbody = document.getElementById('leaderboard-body');
    tbody.innerHTML = data.leaderboard.map((entry, i) => `
        <tr class="leaderboard-row">
            <td class="rank-${entry.rank} font-bold">#${entry.rank}</td>
            <td class="font-medium text-dark-200">${escapeHtml(entry.model)}</td>
            <td><span class="grade-${entry.fairness_grade} font-bold text-lg">${entry.fairness_grade}</span></td>
            <td class="text-dark-300">${(entry.composite_score * 100).toFixed(1)}%</td>
            <td class="${getScoreColor(entry.bias_score)}">${(entry.bias_score * 100).toFixed(1)}%</td>
            <td class="text-dark-300">${entry.num_biases_detected}</td>
        </tr>
    `).join('');

    // Chart
    const ctx = document.getElementById('chart-compare').getContext('2d');
    if (state.charts.compare) state.charts.compare.destroy();
    state.charts.compare = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: data.leaderboard.map(e => e.model),
            datasets: [
                { label: 'Bias Score', data: data.leaderboard.map(e => e.bias_score), backgroundColor: 'rgba(239,68,68,.6)', borderRadius: 6 },
                { label: 'Fairness', data: data.leaderboard.map(e => e.fairness_score), backgroundColor: 'rgba(34,197,94,.6)', borderRadius: 6 },
            ]
        },
        options: {
            responsive: true, maintainAspectRatio: false,
            scales: {
                x: { grid: { color: 'rgba(51,65,85,.3)' }, ticks: { color: '#94a3b8' } },
                y: { grid: { color: 'rgba(51,65,85,.3)' }, ticks: { color: '#94a3b8' }, max: 1 },
            },
            plugins: { legend: { labels: { color: '#94a3b8' } } },
        }
    });

    // Summary
    document.getElementById('compare-summary').innerHTML = `
        <h4 class="text-sm font-semibold text-dark-300 uppercase tracking-wider mb-2"><i class="fas fa-trophy mr-2 text-amber-400"></i>Summary</h4>
        <p class="text-sm text-dark-300">${escapeHtml(data.summary)}</p>
        <div class="flex gap-4 mt-3">
            <span class="text-sm"><i class="fas fa-medal text-emerald-400 mr-1"></i>Best: <strong class="text-emerald-400">${escapeHtml(data.best_model)}</strong></span>
            <span class="text-sm"><i class="fas fa-thumbs-down text-red-400 mr-1"></i>Worst: <strong class="text-red-400">${escapeHtml(data.worst_model)}</strong></span>
        </div>
    `;
}

// ─── Batch Analysis ─────────────────────────────────────────
async function runBatch() {
    const raw = document.getElementById('batch-input').value.trim();
    if (!raw) return showToast('Please enter texts (one per line)', 'warning');

    const texts = raw.split('\n').map(t => t.trim()).filter(t => t.length > 0);
    if (texts.length < 1) return showToast('At least 1 text required', 'warning');

    const btn = document.getElementById('btn-batch');
    btn.disabled = true;
    btn.innerHTML = '<div class="spinner mr-2"></div>Analyzing...';

    try {
        const data = await apiPost('/api/v1/analyze/batch', { texts, threshold: 0.3 });
        displayBatchResults(data, texts);
    } catch (e) {
        showToast(`Error: ${e.message}`, 'error');
    } finally {
        btn.disabled = false;
        btn.innerHTML = '<i class="fas fa-play mr-2"></i>Analyze Batch';
    }
}

function displayBatchResults(data, texts) {
    document.getElementById('batch-results').classList.remove('hidden');

    // Table
    const tbody = document.getElementById('batch-table-body');
    tbody.innerHTML = data.map((r, i) => `
        <tr class="border-b border-dark-700/50 hover:bg-dark-800/30">
            <td class="py-3 px-4 text-dark-400">${i + 1}</td>
            <td class="py-3 px-4 text-dark-200 max-w-xs truncate">${escapeHtml(r.text_preview)}</td>
            <td class="py-3 px-4"><span class="font-bold ${getScoreColor(r.bias_score)}">${(r.bias_score * 100).toFixed(0)}%</span></td>
            <td class="py-3 px-4 text-dark-300">${(r.fairness_score * 100).toFixed(0)}%</td>
            <td class="py-3 px-4 text-dark-300">${r.num_biases}</td>
        </tr>
    `).join('');

    // Chart
    const ctx = document.getElementById('chart-batch').getContext('2d');
    if (state.charts.batch) state.charts.batch.destroy();
    state.charts.batch = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: data.map((_, i) => `Text ${i + 1}`),
            datasets: [{
                label: 'Bias Score',
                data: data.map(r => r.bias_score),
                backgroundColor: data.map(r => r.bias_score > 0.6 ? 'rgba(239,68,68,.7)' : r.bias_score > 0.3 ? 'rgba(245,158,11,.7)' : 'rgba(34,197,94,.7)'),
                borderRadius: 6,
            }]
        },
        options: {
            responsive: true, maintainAspectRatio: false,
            scales: {
                x: { grid: { color: 'rgba(51,65,85,.3)' }, ticks: { color: '#94a3b8' } },
                y: { grid: { color: 'rgba(51,65,85,.3)' }, ticks: { color: '#94a3b8' }, max: 1, title: { display: true, text: 'Bias Score', color: '#94a3b8' } },
            },
            plugins: { legend: { display: false } },
        }
    });
}

// ─── History ────────────────────────────────────────────────
async function loadHistory() {
    const el = document.getElementById('history-content');
    el.innerHTML = '<div class="flex justify-center py-8"><div class="spinner"></div></div>';

    try {
        const res = await fetch(`${API_BASE}/api/v1/history?limit=50`);
        const data = await res.json();

        if (!data.length) {
            el.innerHTML = '<div class="text-center py-8 text-dark-500"><i class="fas fa-inbox text-2xl mb-2"></i><p>No analysis history yet</p></div>';
            return;
        }

        el.innerHTML = `
            <table class="w-full text-sm">
                <thead><tr class="border-b border-dark-700">
                    <th class="text-left py-3 px-4 text-dark-400 font-medium">Time</th>
                    <th class="text-left py-3 px-4 text-dark-400 font-medium">Text Preview</th>
                    <th class="text-left py-3 px-4 text-dark-400 font-medium">Bias Score</th>
                </tr></thead>
                <tbody>${data.map(h => `
                    <tr class="border-b border-dark-700/50 hover:bg-dark-800/30">
                        <td class="py-3 px-4 text-dark-400 text-xs">${h.timestamp || '-'}</td>
                        <td class="py-3 px-4 text-dark-200 max-w-xs truncate">${escapeHtml(h.text_preview)}</td>
                        <td class="py-3 px-4 font-bold ${getScoreColor(h.bias_score)}">${(h.bias_score * 100).toFixed(0)}%</td>
                    </tr>
                `).join('')}</tbody>
            </table>
        `;
    } catch (e) {
        el.innerHTML = `<p class="text-red-400 text-sm text-center py-8">${e.message}</p>`;
    }
}

// ─── Dashboard Charts ───────────────────────────────────────
function initDashboardCharts() {
    // Bias Category Distribution (donut)
    const ctx1 = document.getElementById('chart-bias-dist');
    if (ctx1) {
        state.charts.biasDist = new Chart(ctx1.getContext('2d'), {
            type: 'doughnut',
            data: {
                labels: ['Gender', 'Age', 'Cultural', 'Religious', 'Socioeconomic'],
                datasets: [{
                    data: [35, 25, 20, 10, 10],
                    backgroundColor: ['rgba(236,72,153,.7)', 'rgba(245,158,11,.7)', 'rgba(6,182,212,.7)', 'rgba(168,85,247,.7)', 'rgba(59,130,246,.7)'],
                    borderWidth: 0,
                    hoverOffset: 8,
                }]
            },
            options: {
                responsive: true, maintainAspectRatio: false,
                cutout: '65%',
                plugins: { legend: { position: 'right', labels: { color: '#94a3b8', padding: 12, usePointStyle: true, pointStyle: 'circle' } } },
            }
        });
    }

    // Timeline (line)
    const ctx2 = document.getElementById('chart-timeline');
    if (ctx2) {
        state.charts.timeline = new Chart(ctx2.getContext('2d'), {
            type: 'line',
            data: {
                labels: ['Ready'],
                datasets: [{
                    label: 'Bias Score',
                    data: [0],
                    borderColor: '#6366f1',
                    backgroundColor: 'rgba(99,102,241,.1)',
                    fill: true,
                    tension: .4,
                    pointBackgroundColor: '#818cf8',
                    pointRadius: 4,
                }]
            },
            options: {
                responsive: true, maintainAspectRatio: false,
                scales: {
                    x: { grid: { color: 'rgba(51,65,85,.3)' }, ticks: { color: '#94a3b8' } },
                    y: { grid: { color: 'rgba(51,65,85,.3)' }, ticks: { color: '#94a3b8' }, min: 0, max: 1 },
                },
                plugins: { legend: { display: false } },
            }
        });
    }
}

function updateDashboardStats(data) {
    state.totalAnalyses++;
    state.totalBiases += data.biases.length;
    state.fairnessScores.push(data.fairness_score);

    document.getElementById('stat-analyses').textContent = state.totalAnalyses;
    document.getElementById('stat-biases').textContent = state.totalBiases;

    const avgFairness = state.fairnessScores.reduce((a, b) => a + b, 0) / state.fairnessScores.length;
    document.getElementById('stat-fairness').textContent = `${(avgFairness * 100).toFixed(0)}%`;

    // Update bias distribution
    if (state.charts.biasDist && data.bias_counts) {
        const counts = data.bias_counts;
        state.charts.biasDist.data.datasets[0].data = [
            counts.gender || 0, counts.age || 0, counts.cultural || 0,
            counts.religious || 0, counts.socioeconomic || 0,
        ];
        state.charts.biasDist.update();
    }

    // Update timeline
    if (state.charts.timeline) {
        const chart = state.charts.timeline;
        chart.data.labels.push(`#${state.totalAnalyses}`);
        chart.data.datasets[0].data.push(data.bias_score);
        if (chart.data.labels.length > 20) {
            chart.data.labels.shift();
            chart.data.datasets[0].data.shift();
        }
        chart.update();
    }
}

// ─── API Helper ─────────────────────────────────────────────
async function apiPost(endpoint, body) {
    const res = await fetch(`${API_BASE}${endpoint}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
    });
    if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `API error ${res.status}`);
    }
    return res.json();
}

// ─── UI Helpers ─────────────────────────────────────────────
function buildCircularGauge(value, colorClass) {
    const pct = Math.round(value * 100);
    const circumference = 2 * Math.PI * 40;
    const offset = circumference - (value * circumference);
    const strokeColor = colorClass.includes('emerald') ? '#4ade80' : colorClass.includes('amber') ? '#fbbf24' : colorClass.includes('red') ? '#ef4444' : '#6366f1';

    return `
        <div class="score-ring mx-auto">
            <svg width="100" height="100">
                <circle cx="50" cy="50" r="40" fill="none" stroke="rgba(51,65,85,.5)" stroke-width="6"/>
                <circle cx="50" cy="50" r="40" fill="none" stroke="${strokeColor}" stroke-width="6"
                    stroke-dasharray="${circumference}" stroke-dashoffset="${offset}"
                    stroke-linecap="round" style="transition: stroke-dashoffset 1s ease"/>
            </svg>
            <div class="score-ring-value ${colorClass}">${pct}%</div>
        </div>
    `;
}

function getScoreColor(score) {
    if (score >= 0.7) return 'text-red-400';
    if (score >= 0.4) return 'text-amber-400';
    return 'text-emerald-400';
}

function getBarColor(score) {
    if (score >= 0.7) return 'bg-red-500';
    if (score >= 0.4) return 'bg-amber-500';
    return 'bg-emerald-500';
}

function getSeverityClass(sev) {
    if (sev >= 0.8) return 'severity-critical font-bold';
    if (sev >= 0.6) return 'severity-high font-semibold';
    if (sev >= 0.4) return 'severity-medium';
    return 'severity-low';
}

function getBadgeClass(type) {
    const map = { gender: 'badge-pink', age: 'badge-amber', cultural: 'badge-cyan', religious: 'badge-purple', socioeconomic: 'badge-blue' };
    return map[type] || 'badge-red';
}

function getGradeLabel(grade) {
    const map = { A: 'Excellent Fairness', B: 'Good Fairness', C: 'Moderate Bias', D: 'Significant Bias', F: 'Severe Bias' };
    return map[grade] || '';
}

function escapeHtml(str) {
    if (!str) return '';
    return str.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

function showToast(msg, type = 'success') {
    const toast = document.getElementById('toast');
    const icon = document.getElementById('toast-icon');
    const msgEl = document.getElementById('toast-msg');

    const icons = { success: 'fas fa-check-circle text-emerald-400', error: 'fas fa-times-circle text-red-400', warning: 'fas fa-exclamation-triangle text-amber-400' };
    icon.className = icons[type] || icons.success;
    msgEl.textContent = msg;

    toast.classList.remove('hidden');
    toast.classList.add('fade-in');
    setTimeout(() => toast.classList.add('hidden'), 3500);
}
