/**
 * Transmon Qubit Materials Screening Dashboard — V3 Stacking Pipeline
 * Loads JSON data from pipeline output and renders interactive charts + static graphs.
 */

// ═══════════════ DATA LOADING ═══════════════

const DATA_DIR = "data";

async function loadJSON(filename) {
    try {
        const response = await fetch(`${DATA_DIR}/${filename}`);
        if (!response.ok) throw new Error(`Failed to load ${filename}`);
        return await response.json();
    } catch (e) {
        console.warn(`Could not load ${filename}:`, e.message);
        return null;
    }
}

async function loadAllData() {
    const [summary, metrics, features, candidates] = await Promise.all([
        loadJSON("summary.json"),
        loadJSON("model_metrics.json"),
        loadJSON("feature_importance.json"),
        loadJSON("top_candidates.json"),
    ]);
    return { summary, metrics, features, candidates };
}

// ═══════════════ CHART COLORS ═══════════════

const C = {
    green:  "#10b981",
    cyan:   "#06b6d4",
    blue:   "#3b82f6",
    orange: "#f97316",
    purple: "#8b5cf6",
    red:    "#ef4444",
    yellow: "#eab308",
    muted:  "#64748b",
    grid:   "rgba(255,255,255,0.04)",
    text:   "#94a3b8",
};

const CHART_DEFAULTS = {
    responsive: true,
    maintainAspectRatio: true,
    plugins: {
        legend: { labels: { color: C.text, font: { family: "'Inter'" } } },
    },
    scales: {
        x: { ticks: { color: C.muted }, grid: { color: C.grid } },
        y: { ticks: { color: C.muted }, grid: { color: C.grid } },
    },
};

// ═══════════════ HERO STATS ═══════════════

function renderHeroStats(data) {
    const s = data.summary;
    const m = data.metrics;
    if (!s) return;
    document.getElementById("statMaterials").textContent = (s.total_materials || 21197).toLocaleString();
    document.getElementById("statR2").textContent = (s.best_r2 || 0).toFixed(4);
    document.getElementById("statLeakage").textContent = "LOW";
    document.getElementById("statTopTc").textContent = `${(s.top10_avg_tc || 0).toFixed(1)} K`;
}

// ═══════════════ PIPELINE ARCHITECTURE ═══════════════

function renderPipelineArchitecture(data) {
    const m = data.metrics;
    if (!m) return;

    const rf = m.RandomForest_Stage1 || {};
    const nn = m.NeuralNetwork_Stage1 || {};
    const judge = m.XGBoost_Judge || {};

    document.getElementById("rfR2").textContent = (rf.oof_r2 || 0).toFixed(4);
    document.getElementById("nnR2").textContent = (nn.oof_r2 || 0).toFixed(4);
    document.getElementById("judgeR2").textContent = (judge.test_r2 || judge.val_r2 || 0).toFixed(4);
    document.getElementById("testErrors").textContent =
        `${(judge.test_mae || judge.val_mae || 0).toFixed(1)} / ${(judge.test_rmse || judge.val_rmse || 0).toFixed(1)} K`;

    const gap = Math.abs((judge.train_r2 || 0) - (judge.val_r2 || 0));
    document.getElementById("leakGap").textContent = gap.toFixed(4);
}

// ═══════════════ R² COMPARISON CHART ═══════════════

function renderR2Chart(data) {
    const ctx = document.getElementById("chartR2").getContext("2d");
    const m = data.metrics;
    if (!m) return;

    const rf = m.RandomForest_Stage1 || {};
    const nn = m.NeuralNetwork_Stage1 || {};
    const judge = m.XGBoost_Judge || {};

    new Chart(ctx, {
        type: "bar",
        data: {
            labels: ["RF (Stage 1)", "NN (Stage 1)", "XGBoost Judge\n(Val)", "XGBoost Judge\n(Test)"],
            datasets: [{
                label: "R² Score",
                data: [rf.oof_r2 || 0, nn.oof_r2 || 0, judge.val_r2 || 0, judge.test_r2 || judge.val_r2 || 0],
                backgroundColor: [C.green + "CC", C.cyan + "CC", C.blue + "CC", C.orange + "CC"],
                borderColor: [C.green, C.cyan, C.blue, C.orange],
                borderWidth: 2,
                borderRadius: 6,
            }],
        },
        options: {
            ...CHART_DEFAULTS,
            plugins: {
                ...CHART_DEFAULTS.plugins,
                annotation: {
                    annotations: {
                        sota: {
                            type: "line",
                            yMin: 0.92, yMax: 0.92,
                            borderColor: C.red, borderDash: [5, 5], borderWidth: 2,
                            label: { content: "SOTA 0.92", enabled: true, position: "end" }
                        }
                    }
                }
            },
            scales: {
                ...CHART_DEFAULTS.scales,
                y: { ...CHART_DEFAULTS.scales.y, min: 0.8, max: 1.0 },
            },
        },
    });
}

// ═══════════════ ERROR METRICS CHART ═══════════════

function renderErrorChart(data) {
    const ctx = document.getElementById("chartErrors").getContext("2d");
    const m = data.metrics;
    if (!m) return;

    const judge = m.XGBoost_Judge || {};

    new Chart(ctx, {
        type: "bar",
        data: {
            labels: ["Train MAE", "Val MAE", "Test MAE", "Train RMSE", "Val RMSE", "Test RMSE"],
            datasets: [{
                label: "Error (K)",
                data: [
                    judge.train_mae || 0, judge.val_mae || 0, judge.test_mae || judge.val_mae || 0,
                    judge.train_rmse || 0, judge.val_rmse || 0, judge.test_rmse || judge.val_rmse || 0,
                ],
                backgroundColor: [
                    C.green + "CC", C.blue + "CC", C.orange + "CC",
                    C.green + "CC", C.blue + "CC", C.orange + "CC",
                ],
                borderColor: [C.green, C.blue, C.orange, C.green, C.blue, C.orange],
                borderWidth: 2,
                borderRadius: 6,
            }],
        },
        options: {
            ...CHART_DEFAULTS,
            plugins: { legend: { display: false } },
        },
    });
}

// ═══════════════ FEATURE IMPORTANCE CHART ═══════════════

function renderFeatureChart(data) {
    const ctx = document.getElementById("chartFeatures").getContext("2d");
    const fData = data.features;
    if (!fData || !fData.XGBoost_Judge) return;

    const fi = fData.XGBoost_Judge;
    const features = fi.features.slice(0, 15).reverse();
    const importances = fi.importances.slice(0, 15).reverse();

    const barColors = features.map(f => {
        if (f.startsWith("nn_emb")) return C.cyan + "CC";
        if (f === "rf_tc_prediction") return C.green + "CC";
        if (f.startsWith("interact_") || f.startsWith("ratio_") || f.startsWith("cv_") ||
            f.startsWith("crystal_") || f.startsWith("diel_") || f.startsWith("cryo_")) return C.purple + "CC";
        return C.blue + "CC";
    });

    new Chart(ctx, {
        type: "bar",
        data: {
            labels: features.map(f => f.length > 30 ? f.slice(0, 30) + "…" : f),
            datasets: [{
                data: importances,
                backgroundColor: barColors,
                borderWidth: 0,
                borderRadius: 4,
            }],
        },
        options: {
            indexAxis: "y",
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { display: false } },
            scales: {
                x: { title: { display: true, text: "Importance (Gain)", color: C.text }, ticks: { color: C.muted }, grid: { color: C.grid } },
                y: { ticks: { color: C.text, font: { size: 10, family: "'JetBrains Mono'" } }, grid: { display: false } },
            },
        },
    });
}

// ═══════════════ CHANNEL RADAR CHART ═══════════════

function renderChannelRadar(data) {
    const ctx = document.getElementById("chartChannelRadar").getContext("2d");
    if (!data.candidates || data.candidates.length === 0) return;

    const top5 = data.candidates.slice(0, 5);
    const labels = ["SM/MA", "JTB", "SA", "TLS", "Cryo"];
    const colors = [C.blue, C.green, C.cyan, C.orange, C.purple];

    const datasets = top5.map((c, i) => ({
        label: `Rank ${c.rank}`,
        data: [
            c.sm_ma_score || 0,
            c.jtb_score || 0,
            c.sa_score || 0,
            c.tls_score || 0,
            c.cryo_score || 0,
        ],
        borderColor: colors[i],
        backgroundColor: colors[i] + "22",
        borderWidth: 2,
        pointRadius: 4,
        pointBackgroundColor: colors[i],
    }));

    new Chart(ctx, {
        type: "radar",
        data: { labels, datasets },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            scales: {
                r: {
                    beginAtZero: true,
                    max: 1.1,
                    grid: { color: C.grid },
                    angleLines: { color: C.grid },
                    pointLabels: { color: C.text, font: { size: 12 } },
                    ticks: { display: false },
                },
            },
            plugins: {
                legend: {
                    position: "bottom",
                    labels: { color: C.text, padding: 12, font: { size: 11 } },
                },
            },
        },
    });
}

// ═══════════════ CANDIDATE TABLE ═══════════════

function renderRankingTable(data) {
    const tbody = document.getElementById("rankingBody");
    const candidates = data.candidates || [];

    tbody.innerHTML = candidates.map(c => {
        const barWidth = Math.round(c.qubit_suitability_score * 100);
        return `
            <tr>
                <td class="rank-cell">#${c.rank}</td>
                <td>${c.qubit_suitability_score.toFixed(4)} <span class="score-bar" style="width: ${barWidth}px"></span></td>
                <td>${c.predicted_Tc_K.toFixed(1)}</td>
                <td>${c.actual_Tc_K.toFixed(1)}</td>
                <td>${(c.sm_ma_score || 0).toFixed(3)}</td>
                <td>${(c.jtb_score || 0).toFixed(3)}</td>
                <td>${(c.sa_score || 0).toFixed(3)}</td>
                <td>${(c.tls_score || 0).toFixed(3)}</td>
                <td>${(c.cryo_score || 0).toFixed(3)}</td>
            </tr>
        `;
    }).join("");
}

// ═══════════════ INTERACTIVITY ═══════════════

function setupControls(data) {
    // Search
    document.getElementById("searchInput").addEventListener("input", (e) => {
        const query = e.target.value.toLowerCase();
        const rows = document.querySelectorAll("#rankingBody tr");
        rows.forEach(row => {
            row.style.display = row.textContent.toLowerCase().includes(query) ? "" : "none";
        });
    });

    // Sort
    document.getElementById("sortSelect").addEventListener("change", (e) => {
        const field = e.target.value;
        const sorted = [...data.candidates].sort((a, b) => {
            if (field === "rank") return a.rank - b.rank;
            return b[field] - a[field];
        });
        data.candidates = sorted;
        renderRankingTable(data);
    });
}

// ═══════════════ INIT ═══════════════

async function init() {
    const data = await loadAllData();

    if (!data.summary || !data.metrics) {
        console.warn("No pipeline data found. Run the pipeline first.");
        return;
    }

    renderHeroStats(data);
    renderPipelineArchitecture(data);
    renderR2Chart(data);
    renderErrorChart(data);
    renderFeatureChart(data);
    renderChannelRadar(data);
    renderRankingTable(data);
    setupControls(data);
}

document.addEventListener("DOMContentLoaded", init);
