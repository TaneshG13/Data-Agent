const TAB_META = {
  "agent-studio": {
    title: "Agent Studio",
    subtitle: "Ask natural-language analytics questions or run automated API & Pandas ETL pipelines.",
  },
  "sql-workbench": {
    title: "SQL Workbench",
    subtitle: "Inspect PostgreSQL tables and run validated read-only SQL queries.",
  },
  "etl-studio": {
    title: "ETL & Data Files",
    subtitle: "Extract JSON APIs, run AI-generated Pandas transforms, and inspect datasets in data/.",
  },
  "graphs-system": {
    title: "Graphs & System",
    subtitle: "Inspect compiled LangGraph agent workflows, database connectivity, and cache state.",
  },
};

const state = {
  agentMode: "auto",
  lastSqlResult: null,
  schemaLoaded: false,
  filesLoaded: false,
  graphsLoaded: false,
};

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

function clearNode(node) {
  while (node.firstChild) node.removeChild(node.firstChild);
}

async function apiFetch(url, options = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || `Request failed (${res.status})`);
  }
  return data;
}

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function renderDataTable(container, columns, rows) {
  clearNode(container);
  if (!columns || columns.length === 0) {
    container.appendChild(el("div", "muted", "No columns returned."));
    return;
  }

  const table = el("table", "data-table");
  const thead = document.createElement("thead");
  const headRow = document.createElement("tr");
  columns.forEach((col) => headRow.appendChild(el("th", "", col)));
  thead.appendChild(headRow);
  table.appendChild(thead);

  const tbody = document.createElement("tbody");
  if (!rows || rows.length === 0) {
    const tr = document.createElement("tr");
    const td = el("td", "muted", "0 rows returned.");
    td.colSpan = columns.length;
    tr.appendChild(td);
    tbody.appendChild(tr);
  } else {
    rows.forEach((row) => {
      const tr = document.createElement("tr");
      row.forEach((cell) => {
        const val = cell === null || cell === undefined ? "NULL" : String(cell);
        const td = el("td", cell === null ? "muted" : "", val);
        td.title = val;
        tr.appendChild(td);
      });
      tbody.appendChild(tr);
    });
  }
  table.appendChild(tbody);
  container.appendChild(table);
}

// ---------------- Navigation ----------------

async function switchTab(tabId, { autorun = false } = {}) {
  if (!TAB_META[tabId]) return;
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.tab === tabId);
  });
  document.querySelectorAll(".tab-panel").forEach((panel) => {
    panel.classList.toggle("active", panel.id === `tab-${tabId}`);
  });

  const meta = TAB_META[tabId];
  document.getElementById("page-title").textContent = meta.title;
  document.getElementById("page-subtitle").textContent = meta.subtitle;

  if (tabId === "sql-workbench") {
    if (!state.schemaLoaded) await loadSchema(false);
    if (autorun) await runWorkbenchSql();
  }
  if (tabId === "etl-studio" && !state.filesLoaded) {
    await loadFiles({ autoPreviewFirst: true });
  }
  if (tabId === "graphs-system" && !state.graphsLoaded) {
    await loadGraphs();
  }
}

// ---------------- Health & Cache ----------------

async function refreshHealth() {
  const dbPill = document.getElementById("pill-db");
  const llmPill = document.getElementById("pill-llm");
  const cachePill = document.getElementById("pill-cache");
  const container = document.getElementById("system-health-cards");

  try {
    const health = await apiFetch("/api/health");

    if (health.database.connected) {
      dbPill.textContent = `DB: ${health.database.database} (${health.database.table_count} tables)`;
      dbPill.className = "pill pill-ok";
    } else {
      dbPill.textContent = "DB: Disconnected";
      dbPill.className = "pill pill-err";
    }

    if (health.llm.api_key_configured) {
      llmPill.textContent = `LLM: ${health.llm.provider} Ready`;
      llmPill.className = "pill pill-ok";
    } else {
      llmPill.textContent = "LLM: Missing API Key";
      llmPill.className = "pill pill-err";
    }

    if (health.cache.backend === "redis") {
      cachePill.textContent = "Cache: Redis";
      cachePill.className = "pill pill-ok";
    } else {
      cachePill.textContent = "Cache: Memory Fallback";
      cachePill.className = "pill pill-warn";
    }

    clearNode(container);
    const boxes = [
      {
        title: "PostgreSQL Database",
        lines: health.database.connected
          ? [
              "Status: Connected",
              `Database: ${health.database.database} @ ${health.database.host}:${health.database.port}`,
              `Tables in public: ${health.database.table_count}`,
              `${health.database.version || ""}`,
            ]
          : ["Status: Offline", `Error: ${health.database.error || "Unknown"}`],
      },
      {
        title: "DeepSeek LLM Configuration",
        lines: [
          `Low-effort model: ${health.llm.models.low}`,
          `High-effort model: ${health.llm.models.high}`,
          `API Key configured: ${health.llm.api_key_configured ? "Yes" : "No"}`,
        ],
      },
      {
        title: "Caching Layer",
        lines: [
          `Active backend: ${health.cache.backend}`,
          `Redis URL: ${health.cache.url}`,
          health.cache.note ? `Note: ${health.cache.note}` : "Redis connected",
        ],
      },
      {
        title: "Data Directory",
        lines: [`Tracked files under data/: ${health.data_files_count}`],
      },
    ];

    boxes.forEach((box) => {
      const card = el("div", "health-box");
      card.appendChild(el("h4", "", box.title));
      box.lines.filter(Boolean).forEach((line) => card.appendChild(el("div", "muted", line)));
      container.appendChild(card);
    });
  } catch (err) {
    dbPill.textContent = "Health Error";
    dbPill.className = "pill pill-err";
    clearNode(container);
    container.appendChild(el("div", "muted", err.message));
  }
}

// ---------------- Agent Studio ----------------

function appendChatMessage(role, text, metaLabel) {
  const history = document.getElementById("chat-history");
  const empty = history.querySelector(".empty-state");
  if (empty) empty.remove();

  const bubble = el("div", `msg ${role === "user" ? "msg-user" : "msg-agent"}`);
  if (metaLabel) bubble.appendChild(el("div", "msg-meta", metaLabel));
  bubble.appendChild(el("div", "", text));
  history.appendChild(bubble);
  history.scrollTop = history.scrollHeight;
}

function renderAgentTrace(result) {
  const traceList = document.getElementById("trace-steps");
  const traceMeta = document.getElementById("trace-meta");
  const detailsTitle = document.getElementById("inspector-details-title");
  const detailsBody = document.getElementById("inspector-details-body");
  const safetyBadge = document.getElementById("safety-badge");

  traceMeta.textContent = `${result.route.toUpperCase()} • ${result.duration_ms} ms`;
  clearNode(traceList);

  (result.steps || []).forEach((step) => {
    const item = el("div", "trace-item");
    const head = el("div", "trace-item-head");
    head.appendChild(el("span", "", step.node));
    const statusBadge = el(
      "span",
      `badge ${step.status === "blocked" ? "badge-err" : "badge-ok"}`,
      step.status
    );
    head.appendChild(statusBadge);
    item.appendChild(head);
    if (step.summary) {
      item.appendChild(el("div", "trace-item-body", step.summary));
    }
    traceList.appendChild(item);
  });

  clearNode(detailsBody);
  safetyBadge.classList.add("hidden");

  if (result.sql_details) {
    detailsTitle.textContent = "SQL Analyst Artifacts";
    const isSafe = String(result.sql_details.is_safe).toLowerCase() === "yes";
    safetyBadge.textContent = isSafe ? "Judge: SAFE" : "Judge: BLOCKED";
    safetyBadge.className = `badge ${isSafe ? "badge-ok" : "badge-err"}`;

    if (result.sql_details.curated_question) {
      detailsBody.appendChild(el("div", "detail-label", "Curated Question"));
      detailsBody.appendChild(el("div", "muted", result.sql_details.curated_question));
    }

    detailsBody.appendChild(el("div", "detail-label", "Generated SQL"));
    detailsBody.appendChild(el("pre", "", result.sql_details.generated_sql || "(none)"));

    if (result.sql_details.safety_comments) {
      detailsBody.appendChild(el("div", "detail-label", "SQL Judge Comments"));
      detailsBody.appendChild(el("div", "muted", result.sql_details.safety_comments));
    }

    if (result.sql_details.raw_result) {
      detailsBody.appendChild(el("div", "detail-label", "Raw Execution Result"));
      detailsBody.appendChild(el("pre", "", result.sql_details.raw_result));
    }
  } else if (result.etl_details) {
    detailsTitle.textContent = "ETL Analyst Tool Calls";
    const calls = result.etl_details.tool_calls || [];
    if (calls.length === 0) {
      detailsBody.appendChild(el("div", "muted", "No ETL tools were invoked."));
    } else {
      calls.forEach((call) => {
        detailsBody.appendChild(el("div", "detail-label", `Tool: ${call.name}`));
        detailsBody.appendChild(el("pre", "", JSON.stringify(call.args, null, 2)));
        if (call.output) {
          detailsBody.appendChild(el("div", "detail-label", "Tool Output"));
          detailsBody.appendChild(el("pre", "", call.output));
        }
      });
    }
  }
}

async function handleAgentSubmit(event) {
  event.preventDefault();
  const input = document.getElementById("agent-input");
  const submitBtn = document.getElementById("agent-submit-btn");
  const statusText = document.getElementById("agent-status-text");
  const query = input.value.trim();
  if (!query) return;

  appendChatMessage("user", query, `User • ${state.agentMode.toUpperCase()}`);
  input.value = "";
  submitBtn.disabled = true;
  statusText.textContent = "Running LangGraph pipeline…";

  try {
    const result = await apiFetch("/api/agent/run", {
      method: "POST",
      body: JSON.stringify({ query, mode: state.agentMode }),
    });
    appendChatMessage(
      "agent",
      result.final_answer || "(No final response text)",
      `${result.route.toUpperCase()} Analyst • ${result.duration_ms} ms`
    );
    renderAgentTrace(result);
    statusText.textContent = "Completed";
    if (result.route === "etl") loadFiles();
  } catch (err) {
    appendChatMessage("agent", `Error: ${err.message}`, "Pipeline Error");
    statusText.textContent = `Error: ${err.message}`;
  } finally {
    submitBtn.disabled = false;
  }
}

// ---------------- SQL Workbench ----------------

async function loadSchema(refresh = false) {
  const container = document.getElementById("schema-tables");
  const note = document.getElementById("schema-cache-note");
  clearNode(container);
  container.appendChild(el("div", "muted", "Loading PostgreSQL schema…"));

  try {
    const data = await apiFetch(`/api/schema?refresh=${refresh ? "true" : "false"}`);
    state.schemaLoaded = true;
    note.textContent = `Schema: ${data.schema} • ${data.tables.length} tables (${data.cached ? "cached" : "live"})`;
    clearNode(container);

    data.tables.forEach((tbl) => {
      const card = el("div", "schema-table-card");
      const head = el("div", "schema-table-head");
      head.appendChild(el("span", "", tbl.name));
      head.appendChild(el("span", "badge", `${tbl.row_count} rows`));
      head.title = "Click to load sample SELECT query";
      head.addEventListener("click", () => {
        document.getElementById("sql-editor").value = `SELECT * FROM public.${tbl.name} LIMIT 25;`;
        runWorkbenchSql();
      });
      card.appendChild(head);

      const cols = el("div", "schema-cols");
      tbl.columns.forEach((col) => {
        const row = el("div", "schema-col-row");
        row.appendChild(el("span", "", col.name));
        row.appendChild(el("span", "schema-col-type", col.type));
        cols.appendChild(row);
      });
      card.appendChild(cols);
      container.appendChild(card);
    });
  } catch (err) {
    clearNode(container);
    container.appendChild(el("div", "muted", `Schema error: ${err.message}`));
  }
}

async function runWorkbenchSql() {
  const query = document.getElementById("sql-editor").value;
  const limit = Number(document.getElementById("sql-limit").value) || 200;
  const statusEl = document.getElementById("sql-status");
  const metaEl = document.getElementById("sql-result-meta");
  const resultsEl = document.getElementById("sql-results-container");
  const exportBtn = document.getElementById("export-sql-csv-btn");

  statusEl.textContent = "Executing read-only query…";
  try {
    const res = await apiFetch("/api/sql/execute", {
      method: "POST",
      body: JSON.stringify({ query, limit }),
    });
    state.lastSqlResult = res;
    exportBtn.disabled = !res.rows || res.rows.length === 0;
    metaEl.textContent = `${res.row_count} rows${res.truncated ? " (truncated)" : ""} • ${res.duration_ms} ms`;
    statusEl.textContent = "Query succeeded";
    renderDataTable(resultsEl, res.columns, res.rows);
  } catch (err) {
    state.lastSqlResult = null;
    exportBtn.disabled = true;
    statusEl.textContent = `Error: ${err.message}`;
    metaEl.textContent = "Error";
    clearNode(resultsEl);
    resultsEl.appendChild(el("div", "muted", err.message));
  }
}

function exportLastSqlCsv() {
  const res = state.lastSqlResult;
  if (!res || !res.columns) return;
  const escapeCsv = (val) => {
    const s = val === null || val === undefined ? "" : String(val);
    return /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  const lines = [
    res.columns.map(escapeCsv).join(","),
    ...res.rows.map((row) => row.map(escapeCsv).join(",")),
  ];
  const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "query_result.csv";
  a.click();
  URL.revokeObjectURL(url);
}

// ---------------- ETL & Data Files ----------------

async function loadFiles({ autoPreviewFirst = false } = {}) {
  const listEl = document.getElementById("files-list");
  const selectEl = document.getElementById("transform-input-select");
  clearNode(listEl);
  listEl.appendChild(el("div", "muted", "Loading files…"));

  try {
    const data = await apiFetch("/api/files");
    state.filesLoaded = true;
    clearNode(listEl);
    clearNode(selectEl);

    if (!data.files || data.files.length === 0) {
      listEl.appendChild(el("div", "muted", "No files found in data/."));
      return;
    }

    let firstPreviewPath = null;
    data.files.forEach((f) => {
      if (f.previewable) {
        if (!firstPreviewPath || f.path.includes("extracted_data")) {
          firstPreviewPath = f.path;
        }
        const opt = document.createElement("option");
        opt.value = f.path;
        opt.textContent = f.project_relative_path;
        selectEl.appendChild(opt);
      }

      const row = el("div", "file-row");
      const left = document.createElement("div");
      left.appendChild(el("div", "file-path", f.project_relative_path));
      left.appendChild(el("div", "file-meta", `${f.format.toUpperCase()} • ${formatBytes(f.size_bytes)}`));
      row.appendChild(left);
      row.appendChild(el("span", "badge", f.previewable ? "Preview" : "File"));
      if (f.previewable) {
        row.addEventListener("click", () => previewFile(f.path));
      }
      listEl.appendChild(row);
    });

    if (autoPreviewFirst && firstPreviewPath) {
      await previewFile(firstPreviewPath);
    }
  } catch (err) {
    clearNode(listEl);
    listEl.appendChild(el("div", "muted", `Error: ${err.message}`));
  }
}

async function previewFile(relPath) {
  const titleEl = document.getElementById("preview-title");
  const subEl = document.getElementById("preview-subtitle");
  const badgeEl = document.getElementById("preview-badge");
  const container = document.getElementById("file-preview-container");

  titleEl.textContent = relPath;
  subEl.textContent = "Loading preview…";
  clearNode(container);

  try {
    const data = await apiFetch(`/api/files/preview?path=${encodeURIComponent(relPath)}&limit=100`);
    subEl.textContent = `${data.project_relative_path} (${data.format.toUpperCase()})`;
    badgeEl.textContent = `${data.total_rows} total rows`;
    badgeEl.classList.remove("hidden");
    renderDataTable(container, data.columns, data.rows);
  } catch (err) {
    subEl.textContent = `Preview failed: ${err.message}`;
    badgeEl.classList.add("hidden");
  }
}

async function handleExtractSubmit(event) {
  event.preventDefault();
  const btn = document.getElementById("extract-submit-btn");
  const banner = document.getElementById("extract-result");
  const url = document.getElementById("extract-url").value.trim();
  const outputFolder = document.getElementById("extract-folder").value.trim();
  const format = document.getElementById("extract-format").value;

  btn.disabled = true;
  banner.className = "status-banner";
  banner.textContent = "Extracting API data…";

  try {
    const res = await apiFetch("/api/etl/extract", {
      method: "POST",
      body: JSON.stringify({ url, output_folder: outputFolder, format }),
    });
    banner.className = "status-banner ok";
    banner.textContent = res.message;
    await loadFiles();
  } catch (err) {
    banner.className = "status-banner err";
    banner.textContent = err.message;
  } finally {
    btn.disabled = false;
  }
}

async function handleTransformSubmit(event) {
  event.preventDefault();
  const btn = document.getElementById("transform-submit-btn");
  const banner = document.getElementById("transform-result");
  const inputPath = document.getElementById("transform-input-select").value;
  const outputFolder = document.getElementById("transform-folder").value.trim();
  const outputFormat = document.getElementById("transform-format").value;
  const instruction = document.getElementById("transform-instruction").value.trim();

  btn.disabled = true;
  banner.className = "status-banner";
  banner.textContent = "Generating & executing Pandas code…";

  try {
    const res = await apiFetch("/api/etl/transform", {
      method: "POST",
      body: JSON.stringify({
        input_file_path: inputPath,
        output_folder: outputFolder,
        output_format: outputFormat,
        instruction,
      }),
    });
    banner.className = "status-banner ok";
    banner.textContent = res.message;
    await loadFiles();
  } catch (err) {
    banner.className = "status-banner err";
    banner.textContent = err.message;
  } finally {
    btn.disabled = false;
  }
}

// ---------------- Graphs & System ----------------

async function loadGraphs() {
  const container = document.getElementById("graphs-container");
  clearNode(container);
  container.appendChild(el("div", "muted", "Loading LangGraph topologies…"));

  try {
    const data = await apiFetch("/api/graphs");
    state.graphsLoaded = true;
    clearNode(container);

    data.graphs.forEach((g) => {
      const card = el("div", "graph-card");
      card.appendChild(el("h4", "", g.title));
      card.appendChild(el("div", "muted", g.description));

      if (g.image_url) {
        const img = document.createElement("img");
        img.src = g.image_url;
        img.alt = `${g.title} diagram`;
        card.appendChild(img);
      }

      if (g.mermaid) {
        const details = document.createElement("details");
        details.appendChild(el("summary", "muted", "View Mermaid Definition"));
        details.appendChild(el("pre", "", g.mermaid));
        card.appendChild(details);
      }
      container.appendChild(card);
    });
  } catch (err) {
    clearNode(container);
    container.appendChild(el("div", "muted", `Failed to load graphs: ${err.message}`));
  }
}

// ---------------- Initialization ----------------

async function init() {
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  document.querySelectorAll(".mode-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.agentMode = btn.dataset.mode;
      document.querySelectorAll(".mode-btn").forEach((b) => {
        b.classList.toggle("active", b === btn);
      });
    });
  });

  document.querySelectorAll(".chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      const mode = chip.dataset.mode || "auto";
      state.agentMode = mode;
      document.querySelectorAll(".mode-btn").forEach((b) => {
        b.classList.toggle("active", b.dataset.mode === mode);
      });
      document.getElementById("agent-input").value = chip.dataset.prompt || "";
      document.getElementById("agent-input").focus();
    });
  });

  document.getElementById("agent-form").addEventListener("submit", handleAgentSubmit);
  document.getElementById("clear-chat-btn").addEventListener("click", () => {
    const history = document.getElementById("chat-history");
    clearNode(history);
    history.appendChild(
      el("div", "empty-state", "Conversation cleared. Ready for a new question or ETL task.")
    );
  });

  document.getElementById("run-sql-btn").addEventListener("click", runWorkbenchSql);
  document.getElementById("sql-editor").addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      runWorkbenchSql();
    }
  });
  document.getElementById("refresh-schema-btn").addEventListener("click", () => loadSchema(true));
  document.getElementById("export-sql-csv-btn").addEventListener("click", exportLastSqlCsv);

  document.getElementById("extract-form").addEventListener("submit", handleExtractSubmit);
  document.getElementById("transform-form").addEventListener("submit", handleTransformSubmit);
  document.getElementById("refresh-files-btn").addEventListener("click", () => loadFiles());

  document.getElementById("refresh-health-btn").addEventListener("click", refreshHealth);
  document.getElementById("clear-cache-btn").addEventListener("click", async () => {
    await apiFetch("/api/cache/clear", { method: "POST" });
    await refreshHealth();
    if (state.schemaLoaded) await loadSchema(true);
  });

  document.getElementById("theme-toggle").addEventListener("click", () => {
    const html = document.documentElement;
    html.dataset.theme = html.dataset.theme === "light" ? "dark" : "light";
  });

  await refreshHealth();

  const params = new URLSearchParams(window.location.search);
  const requestedTab = params.get("tab");
  const autorun = params.get("autorun") === "1";
  if (requestedTab && TAB_META[requestedTab]) {
    await switchTab(requestedTab, { autorun });
  }
}

document.addEventListener("DOMContentLoaded", init);
