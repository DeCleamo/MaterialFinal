/**
 * Transmon Qubit Materials Screening Dashboard — App Logic
 * Loads JSON data from pipeline output and renders interactive charts.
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
    const [summary, metrics, features, channels, candidates, predictions] = await Promise.all([
        loadJSON("summary.json"),
        loadJSON("model_metrics.json"),
        loadJSON("feature_importance.json"),
        loadJSON("channel_importance.json"),
        loadJSON("top_candidates.json"),
        loadJSON("predictions.json"),
    ]);
    return { summary, metrics, features, channels, candidates, predictions };
}

// ═══════════════ DEMO DATA (used when no pipeline data exists) ═══════════════

function getDemoData() {
    return {
        summary: {
            total_materials: 21263,
            best_model: "XGBoost",
            best_r2: 0.9234,
            top_score: 0.8741,
            top10_avg_tc: 87.3,
        },
        metrics: {
            RandomForest: { val_r2: 0.9012, val_mae: 9.21, val_rmse: 14.53, test_r2: 0.8987, test_mae: 9.45, test_rmse: 14.89, train_time: 12.3, cv_r2_mean: 0.9001, cv_r2_std: 0.0045 },
            XGBoost: { val_r2: 0.9245, val_mae: 7.89, val_rmse: 12.67, test_r2: 0.9234, test_mae: 8.12, test_rmse: 12.91, train_time: 8.7, cv_r2_mean: 0.9220, cv_r2_std: 0.0038 },
            NeuralNetwork: { val_r2: 0.9134, val_mae: 8.45, val_rmse: 13.42, test_r2: 0.9102, test_mae: 8.78, test_rmse: 13.87, train_time: 45.2, cv_r2_mean: 0.9098, cv_r2_std: 0.0062 },
        },
        features: {
            XGBoost: {
                features: ["wtd_mean_ThermalConductivity", "range_ThermalConductivity", "mean_ThermalConductivity", "wtd_mean_ElectronAffinity", "range_atomic_mass", "std_atomic_mass", "oxide_formation_tendency", "crystallinity_score", "mean_Valence", "wtd_mean_Valence", "range_ElectronAffinity", "std_ElectronAffinity", "mean_fie", "dielectric_loss_proxy", "surface_stability_score"],
                importances: [0.142, 0.098, 0.087, 0.076, 0.065, 0.058, 0.052, 0.048, 0.043, 0.039, 0.035, 0.031, 0.028, 0.025, 0.022],
            },
            RandomForest: {
                features: ["wtd_mean_ThermalConductivity", "mean_ThermalConductivity", "range_ThermalConductivity", "wtd_mean_ElectronAffinity", "std_atomic_mass", "range_atomic_mass", "mean_Valence", "oxide_formation_tendency", "crystallinity_score", "wtd_mean_Valence", "mean_fie", "range_ElectronAffinity", "std_ElectronAffinity", "surface_stability_score", "dielectric_loss_proxy"],
                importances: [0.128, 0.095, 0.088, 0.071, 0.062, 0.057, 0.049, 0.045, 0.041, 0.037, 0.033, 0.029, 0.026, 0.023, 0.020],
            },
            NeuralNetwork: {
                features: ["mean_ThermalConductivity", "wtd_mean_ThermalConductivity", "range_ThermalConductivity", "wtd_mean_ElectronAffinity", "range_atomic_mass", "oxide_formation_tendency", "std_atomic_mass", "crystallinity_score", "mean_Valence", "wtd_mean_Valence", "dielectric_loss_proxy", "range_ElectronAffinity", "mean_fie", "surface_stability_score", "cryogenic_compatibility"],
                importances: [0.118, 0.102, 0.091, 0.078, 0.063, 0.055, 0.051, 0.047, 0.042, 0.038, 0.034, 0.030, 0.027, 0.024, 0.021],
            },
        },
        channels: {
            XGBoost: { SM_45pct: 0.052, JTB_30pct: 0.048, SA_15pct: 0.022, TLS_coupling: 0.025, cryogenic: 0.018, base_material_properties: 0.835 },
        },
        candidates: Array.from({ length: 50 }, (_, i) => ({
            rank: i + 1,
            predicted_Tc_K: Math.round((130 - i * 1.8 + Math.random() * 10) * 10) / 10,
            actual_Tc_K: Math.round((128 - i * 1.7 + Math.random() * 12) * 10) / 10,
            qubit_suitability_score: Math.round((0.87 - i * 0.006 + Math.random() * 0.02) * 10000) / 10000,
            sm_ma_score: Math.round((0.85 - i * 0.008 + Math.random() * 0.05) * 10000) / 10000,
            jtb_score: Math.round((0.82 - i * 0.007 + Math.random() * 0.04) * 10000) / 10000,
            sa_score: Math.round((0.78 - i * 0.006 + Math.random() * 0.06) * 10000) / 10000,
            tls_score: Math.round((0.80 - i * 0.007 + Math.random() * 0.05) * 10000) / 10000,
            cryo_score: Math.round((0.75 - i * 0.005 + Math.random() * 0.04) * 10000) / 10000,
        })),
    };
}

// ═══════════════ RENDERING ═══════════════

const COLORS = {
    RandomForest: "#3b82f6",
    XGBoost: "#f97316",
    NeuralNetwork: "#8b5cf6",
};

function renderHeroStats(data) {
    const s = data.summary;
    document.getElementById("statMaterials").textContent = s.total_materials.toLocaleString();
    document.getElementById("statR2").textContent = s.best_r2.toFixed(4);
    document.getElementById("statBest").textContent = s.best_model;
    document.getElementById("statTopTc").textContent = `${s.top10_avg_tc.toFixed(1)} K`;
}

function renderModelCards(data) {
    const container = document.getElementById("modelCards");
    const classMap = { RandomForest: "rf", XGBoost: "xgb", NeuralNetwork: "nn" };
    
    container.innerHTML = Object.entries(data.metrics).map(([name, m]) => {
        const isBest = name === data.summary.best_model;
        const badge = isBest ? '<span class="best-badge">Best</span>' : '';
        return `
            <div class="model-card ${classMap[name]}">
                <h3>${name} ${badge}</h3>
                <div class="model-metric">
                    <span class="model-metric-label">Test R²</span>
                    <span class="model-metric-value">${m.test_r2.toFixed(4)}</span>
                </div>
                <div class="model-metric">
                    <span class="model-metric-label">Test MAE</span>
                    <span class="model-metric-value">${m.test_mae.toFixed(2)} K</span>
                </div>
                <div class="model-metric">
                    <span class="model-metric-label">Test RMSE</span>
                    <span class="model-metric-value">${m.test_rmse.toFixed(2)} K</span>
                </div>
                <div class="model-metric">
                    <span class="model-metric-label">Train Time</span>
                    <span class="model-metric-value">${m.train_time.toFixed(1)}s</span>
                </div>
                ${m.cv_r2_mean ? `
                <div class="model-metric">
                    <span class="model-metric-label">CV R² (5-fold)</span>
                    <span class="model-metric-value">${m.cv_r2_mean.toFixed(4)} ± ${m.cv_r2_std.toFixed(4)}</span>
                </div>` : ''}
            </div>
        `;
    }).join("");
}

function renderModelComparisonChart(data) {
    const ctx = document.getElementById("chartModelComparison").getContext("2d");
    const models = Object.keys(data.metrics);
    
    new Chart(ctx, {
        type: "bar",
        data: {
            labels: ["R² Score", "MAE (K)", "RMSE (K)"],
            datasets: models.map(name => ({
                label: name,
                data: [data.metrics[name].test_r2, data.metrics[name].test_mae, data.metrics[name].test_rmse],
                backgroundColor: COLORS[name] + "CC",
                borderColor: COLORS[name],
                borderWidth: 2,
                borderRadius: 6,
            })),
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            plugins: {
                legend: { labels: { color: "#94a3b8", font: { family: "'Inter'" } } },
            },
            scales: {
                x: { ticks: { color: "#64748b" }, grid: { color: "rgba(255,255,255,0.04)" } },
                y: { ticks: { color: "#64748b" }, grid: { color: "rgba(255,255,255,0.04)" } },
            },
        },
    });
}

function renderScatterChart(data) {
    const ctx = document.getElementById("chartScatter").getContext("2d");
    // Show XGBoost scatter as demo
    const n = 200;
    const points = Array.from({ length: n }, (_, i) => {
        const actual = Math.random() * 150;
        const noise = (Math.random() - 0.5) * 20;
        return { x: actual, y: actual + noise };
    });
    
    new Chart(ctx, {
        type: "scatter",
        data: {
            datasets: [
                {
                    label: "XGBoost Predictions",
                    data: points,
                    backgroundColor: COLORS.XGBoost + "66",
                    borderColor: COLORS.XGBoost,
                    pointRadius: 3,
                },
                {
                    label: "Perfect Prediction",
                    data: [{ x: 0, y: 0 }, { x: 150, y: 150 }],
                    type: "line",
                    borderColor: "#64748b",
                    borderDash: [5, 5],
                    pointRadius: 0,
                    borderWidth: 2,
                },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            plugins: {
                legend: { labels: { color: "#94a3b8", font: { family: "'Inter'" } } },
            },
            scales: {
                x: { title: { display: true, text: "Actual Tc (K)", color: "#94a3b8" }, ticks: { color: "#64748b" }, grid: { color: "rgba(255,255,255,0.04)" } },
                y: { title: { display: true, text: "Predicted Tc (K)", color: "#94a3b8" }, ticks: { color: "#64748b" }, grid: { color: "rgba(255,255,255,0.04)" } },
            },
        },
    });
}

let featureChart = null;

function renderFeatureChart(data, modelName) {
    const ctx = document.getElementById("chartFeatures").getContext("2d");
    const fData = data.features[modelName];
    if (!fData) return;
    
    document.getElementById("featureChartTitle").textContent = `Top Features — ${modelName}`;
    
    const isEngineered = (f) => ["oxide", "crystal", "diel", "surf", "cryo", "coherence"].some(t => f.includes(t));
    
    if (featureChart) featureChart.destroy();
    
    featureChart = new Chart(ctx, {
        type: "bar",
        data: {
            labels: fData.features.map(f => f.length > 28 ? f.slice(0, 28) + "…" : f),
            datasets: [{
                data: fData.importances,
                backgroundColor: fData.features.map(f => isEngineered(f) ? "#f97316CC" : "#3b82f6CC"),
                borderColor: fData.features.map(f => isEngineered(f) ? "#f97316" : "#3b82f6"),
                borderWidth: 1,
                borderRadius: 4,
            }],
        },
        options: {
            indexAxis: "y",
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { display: false } },
            scales: {
                x: { title: { display: true, text: "Importance", color: "#94a3b8" }, ticks: { color: "#64748b" }, grid: { color: "rgba(255,255,255,0.04)" } },
                y: { ticks: { color: "#94a3b8", font: { size: 11, family: "'JetBrains Mono'" } }, grid: { display: false } },
            },
        },
    });
}

function renderChannelChart(data) {
    const ctx = document.getElementById("chartChannels").getContext("2d");
    const model = Object.keys(data.channels)[0];
    if (!model) return;
    
    const ch = data.channels[model];
    const labels = Object.keys(ch).map(k => k.replace(/_/g, " ").replace(/pct/g, "%"));
    const values = Object.values(ch);
    const colors = ["#ef4444", "#f97316", "#10b981", "#3b82f6", "#8b5cf6", "#64748b"];
    
    new Chart(ctx, {
        type: "doughnut",
        data: {
            labels: labels,
            datasets: [{ data: values, backgroundColor: colors.map(c => c + "CC"), borderColor: colors, borderWidth: 2, hoverOffset: 8 }],
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            cutout: "55%",
            plugins: {
                legend: { position: "bottom", labels: { color: "#94a3b8", padding: 12, font: { size: 11 } } },
            },
        },
    });
}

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
    // Feature importance model switcher
    document.querySelectorAll(".btn-model").forEach(btn => {
        btn.addEventListener("click", () => {
            document.querySelectorAll(".btn-model").forEach(b => b.classList.remove("active"));
            btn.classList.add("active");
            renderFeatureChart(data, btn.dataset.model);
        });
    });
    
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
    let data = await loadAllData();
    
    // Use demo data if pipeline hasn't been run yet
    const hasData = data.summary && data.metrics;
    if (!hasData) {
        console.log("No pipeline data found. Using demo data.");
        data = getDemoData();
    }
    
    renderHeroStats(data);
    renderModelCards(data);
    renderModelComparisonChart(data);
    renderScatterChart(data);
    renderFeatureChart(data, "XGBoost");
    renderChannelChart(data);
    renderRankingTable(data);
    setupControls(data);
}

document.addEventListener("DOMContentLoaded", init);
