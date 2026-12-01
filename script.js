// Use same-origin relative paths so frontend and backend work seamlessly on Render and locally
const API = "";

const form = document.getElementById("uploadForm");
const fileInput = document.getElementById("csvFile");
const errorMessage = document.getElementById("errorMessage");
const analyseBtn = document.getElementById("analyseBtn");

let latestResults = [];

// Safely display text returned by the API.
function escapeHTML(value) {
    return String(value ?? "").replace(/[&<>"']/g, char => ({
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "'": "&#39;"
    })[char]);
}

// Backend connection check
async function checkBackend() {
    const status = document.getElementById("apiStatus");

    try {
        const response = await fetch(`${API}/api/health`);
        if (!response.ok) throw new Error("Backend unavailable");

        const data = await response.json();

        if (data.model_ready) {
            status.textContent = "● Backend connected • Model ready";
            status.style.background = "#e8f7ee";
            status.style.color = "#187447";
        } else {
            status.textContent = "● Backend connected • Model not ready";
            status.style.background = "#fff2d9";
            status.style.color = "#98630c";
        }
    } catch {
        status.textContent = "● Backend not connected";
        status.style.background = "#ffeaec";
        status.style.color = "#b42332";
    }
}

// Load saved model evaluation metrics
async function loadMetrics() {
    try {
        const response = await fetch(`${API}/api/metrics`);

        if (!response.ok) {
            throw new Error("Metrics are not available.");
        }

        const metrics = await response.json();

        document.getElementById("selectedModel").textContent =
            metrics.selected_model || "Model";

        const percentage = value =>
            `${(Number(value) * 100).toFixed(2)}%`;

        document.getElementById("accuracy").textContent =
            percentage(metrics.test_accuracy);

        document.getElementById("precision").textContent =
            percentage(metrics.test_precision);

        document.getElementById("recall").textContent =
            percentage(metrics.test_recall);

        document.getElementById("f1").textContent =
            percentage(metrics.test_f1);

        document.getElementById("roc").textContent =
            Number(metrics.test_roc_auc).toFixed(4);

        document.getElementById("pr").textContent =
            Number(metrics.test_pr_auc).toFixed(4);

    } catch {
        document.getElementById("selectedModel").textContent =
            "Metrics unavailable";
    }
}

checkBackend();
loadMetrics();

// Selected file name display
fileInput.addEventListener("change", () => {
    document.getElementById("fileName").textContent =
        fileInput.files.length
            ? fileInput.files[0].name
            : "No file selected";
});

// CSV upload and prediction
form.addEventListener("submit", async event => {
    event.preventDefault();

    errorMessage.textContent = "";

    const file = fileInput.files[0];

    if (!file) {
        errorMessage.textContent = "Please select a CSV file.";
        return;
    }

    const averageText =
        document.getElementById("usualAverage").value;

    const stdText =
        document.getElementById("usualStd").value;

    if ((averageText && !stdText) || (!averageText && stdText)) {
        errorMessage.textContent =
            "Enter both spending baseline values, or leave both blank.";
        return;
    }

    const average = Number(averageText || 0);
    const std = Number(stdText || 0);

    if (
        !Number.isFinite(average) ||
        !Number.isFinite(std) ||
        average < 0 ||
        std < 0
    ) {
        errorMessage.textContent =
            "Enter valid non-negative baseline values.";
        return;
    }

    const data = new FormData();

    data.append("file", file);
    data.append("usual_average", averageText || "0");
    data.append("usual_std", stdText || "0");

    analyseBtn.disabled = true;
    analyseBtn.textContent = "Analysing...";

    try {
        const response = await fetch(`${API}/api/predict-csv`, {
            method: "POST",
            body: data
        });

        const result = await response.json();

        if (!response.ok) {
            throw new Error(result.detail || "Analysis failed.");
        }

        latestResults = result.results;

        document.getElementById("resultsSection")
            .classList.remove("hidden");

        const legitCount = result.legitimate_count !== undefined
            ? result.legitimate_count
            : (result.rows_processed - result.fraud_count);

        document.getElementById("totalCount").textContent =
            result.rows_processed;

        document.getElementById("fraudCount").textContent =
            result.fraud_count;

        document.getElementById("legitCount").textContent =
            legitCount;

        document.getElementById("behaviourCount").textContent =
            result.behaviour_alert_count;

        document.getElementById("resultInfo").textContent =
            `${result.filename} | ML threshold: ${result.threshold_percent}% | ` +
            (result.baseline_used
                ? "Spending baseline applied"
                : "No spending baseline applied");

        updateDistribution(
            result.rows_processed,
            result.fraud_count,
            legitCount
        );

        renderRows(latestResults);

        document.getElementById("resultsSection")
            .scrollIntoView({ behavior: "smooth" });

    } catch (error) {
        errorMessage.textContent =
            error.message.includes("Failed to fetch")
                ? "Cannot connect to the backend. Start FastAPI and try again."
                : error.message;
    } finally {
        analyseBtn.disabled = false;
        analyseBtn.textContent = "Analyse CSV →";
    }
});

// Update transaction distribution chart
function updateDistribution(total, fraud, legitimate) {
    const fraudPercent = total ? (fraud / total) * 100 : 0;
    const legitPercent = total ? (legitimate / total) * 100 : 0;

    document.getElementById("chartTotal").textContent = total;

    document.getElementById("fraudBar").style.width =
        `${fraudPercent}%`;

    document.getElementById("legitBar").style.width =
        `${legitPercent}%`;

    document.getElementById("fraudPercent").textContent =
        `${fraudPercent.toFixed(2)}%`;

    document.getElementById("legitPercent").textContent =
        `${legitPercent.toFixed(2)}%`;
}

// Render prediction results table
function renderRows(rows) {
    const body = document.getElementById("resultsBody");

    body.innerHTML = rows.map(item => {
        const fraudClass =
            item.prediction === "Potential Fraud" ? "fraud" : "legit";

        const behaviourClass =
            item.behaviour_alert ? "alert" : "no-alert";

        const z = item.z_score === null
            ? "Not available"
            : `Z-score: ${item.z_score}`;

        return `
            <tr>
                <td>${escapeHTML(item.row)}</td>
                <td>$${Number(item.amount).toFixed(2)}</td>
                <td>${Number(item.fraud_probability).toFixed(2)}%</td>
                <td>
                    <span class="pill ${fraudClass}">
                        ${escapeHTML(item.prediction)}
                    </span>
                </td>
                <td>
                    <span class="pill ${behaviourClass}">
                        ${item.behaviour_alert ? "Alert" : "No alert"}
                    </span>
                </td>
                <td>${escapeHTML(item.behaviour_reason)} (${escapeHTML(z)})</td>
            </tr>
        `;
    }).join("");
}

// Download results as CSV
document.getElementById("downloadBtn")
    .addEventListener("click", () => {

        if (!latestResults.length) return;

        const columns = [
            "row",
            "amount",
            "fraud_probability",
            "prediction",
            "behaviour_alert",
            "z_score",
            "behaviour_reason"
        ];

        const csv = [
            columns.join(","),
            ...latestResults.map(row =>
                columns.map(key => {
                    const value = row[key] ?? "";
                    return `"${String(value).replaceAll('"', '""')}"`;
                }).join(",")
            )
        ].join("\n");

        const blob = new Blob(
            [csv],
            { type: "text/csv;charset=utf-8" }
        );

        const url = URL.createObjectURL(blob);
        const link = document.createElement("a");

        link.href = url;
        link.download = "fraud_detection_results.csv";
        link.click();

        URL.revokeObjectURL(url);
    });
