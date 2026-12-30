(() => {
  "use strict";

  const PRESETS = {
    blitz_3_2: {
      match_speed: "blitz",
      clock_limit: 180,
      clock_increment: 2,
      rated: true,
      auto_match: true,
      target_min_elo: 2200,
      target_max_elo: 2950,
      max_move_time_ms: 4500,
      move_overhead_ms: 450,
      max_sims: 12000,
      root_loops: 4,
      leaf_loops: 2,
    },
    bullet_1_0: {
      match_speed: "bullet",
      clock_limit: 60,
      clock_increment: 0,
      rated: true,
      auto_match: true,
      target_min_elo: 2200,
      target_max_elo: 2950,
      max_move_time_ms: 1400,
      move_overhead_ms: 350,
      max_sims: 6000,
      root_loops: 4,
      leaf_loops: 2,
    },
    bullet_1_1: {
      match_speed: "bullet",
      clock_limit: 60,
      clock_increment: 1,
      rated: true,
      auto_match: true,
      target_min_elo: 2200,
      target_max_elo: 2950,
      max_move_time_ms: 2000,
      move_overhead_ms: 350,
      max_sims: 8000,
      root_loops: 4,
      leaf_loops: 2,
    },
    rapid_10_0: {
      match_speed: "rapid",
      clock_limit: 600,
      clock_increment: 0,
      rated: true,
      auto_match: true,
      target_min_elo: 2200,
      target_max_elo: 3000,
      max_move_time_ms: 8500,
      move_overhead_ms: 500,
      max_sims: 24000,
      root_loops: 4,
      leaf_loops: 2,
    },
    monster: {
      match_speed: "blitz",
      clock_limit: 180,
      clock_increment: 2,
      rated: true,
      auto_match: true,
      target_min_elo: 2800,
      target_max_elo: 3200,
      max_move_time_ms: 5000,
      move_overhead_ms: 450,
      max_sims: 16000,
      root_loops: 4,
      leaf_loops: 2,
    },
    standby: {
      auto_match: false,
      accept_bots: true,
      accept_rated: true,
    },
  };

  let lastSeq = 0;
  let logCount = 0;
  let pollTimer = null;

  const el = (id) => document.getElementById(id);

  function showFeedback(message, type = "ok") {
    const banner = el("feedback-banner");
    banner.textContent = message;
    banner.className = `feedback-banner ${type}`;
    banner.hidden = false;
  }

  function clearFeedback() {
    const banner = el("feedback-banner");
    banner.hidden = true;
    banner.textContent = "";
  }

  function formatUptime(sec) {
    const total = Math.max(0, Math.floor(sec || 0));
    const h = Math.floor(total / 3600);
    const m = Math.floor((total % 3600) / 60);
    const s = total % 60;
    if (h > 0) return `${h}j ${m}m ${s}d`;
    if (m > 0) return `${m}m ${s}d`;
    return `${s}d`;
  }

  async function apiJson(url, options = {}) {
    const resp = await fetch(url, {
      cache: "no-store",
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
      ...options,
    });
    let data = {};
    try {
      data = await resp.json();
    } catch {
      data = {};
    }
    if (!resp.ok) {
      const msg = data.detail || data.error || `HTTP ${resp.status}`;
      throw new Error(msg);
    }
    return data;
  }

  function renderAccount(acct) {
    el("acct-username").textContent = acct.username || "Belum Terhubung";
    el("acct-bot-badge").hidden = !acct.is_bot;
    el("acct-token-source").textContent = acct.has_token ? `token: ${acct.token_source}` : "token: kosong";

    const profileLink = el("acct-profile-link");
    const tvLink = el("acct-tv-link");
    if (acct.profile_url) {
      profileLink.href = acct.profile_url;
      profileLink.hidden = false;
    } else {
      profileLink.hidden = true;
    }
    if (acct.tv_url) {
      tvLink.href = acct.tv_url;
      tvLink.hidden = false;
    } else {
      tvLink.hidden = true;
    }

    const errEl = el("acct-error");
    if (acct.error) {
      errEl.textContent = acct.error;
      errEl.hidden = false;
      el("token-details").open = true;
    } else {
      errEl.textContent = "";
      errEl.hidden = true;
    }

    el("upgrade-cta").hidden = !(acct.username && !acct.is_bot && !acct.error);

    const perfs = acct.perfs || {};
    for (const sp of ["bullet", "blitz", "rapid", "classical"]) {
      const p = perfs[sp] || {};
      const ratingText = p.rating != null ? `${p.rating}${p.prov ? "?" : ""}` : "-";
      el(`perf-${sp}`).textContent = ratingText;
      el(`perf-${sp}-g`).textContent = `${p.games || 0} game`;
    }
  }

  async function loadAccount() {
    try {
      const acct = await apiJson("/api/account");
      renderAccount(acct);
    } catch (err) {
      showFeedback(`Gagal memuat akun: ${err.message}`, "error");
    }
  }

  async function loadOptions() {
    try {
      const opts = await apiJson("/api/options");
      const sel = el("checkpoint-select");
      sel.innerHTML = "";
      for (const ckpt of opts.checkpoints || []) {
        const opt = document.createElement("option");
        opt.value = ckpt.path;
        opt.textContent = ckpt.label;
        sel.appendChild(opt);
      }
      if (opts.default_checkpoint) {
        sel.value = opts.default_checkpoint;
      }
      const bookTxt = opts.opening_book_available ? `${opts.opening_book_size_mb} MB` : "tidak ada";
      const syzTxt = opts.syzygy_available ? `${opts.syzygy_count} file` : "off";
      el("assets-summary").textContent = `Book: ${bookTxt} | Syzygy: ${syzTxt}`;
    } catch (err) {
      showFeedback(`Gagal memuat opsi engine: ${err.message}`, "error");
    }
  }

  function applyPreset(name) {
    const p = PRESETS[name];
    if (!p) return;
    if (p.match_speed) {
      const radio = document.querySelector(`input[name="match_speed"][value="${p.match_speed}"]`);
      if (radio) radio.checked = true;
    }
    if (typeof p.rated === "boolean") {
      const radio = document.querySelector(`input[name="rated_mode"][value="${p.rated ? "rated" : "casual"}"]`);
      if (radio) radio.checked = true;
    }
    if (p.clock_limit != null) el("clock-limit").value = String(p.clock_limit);
    if (p.clock_increment != null) el("clock-increment").value = String(p.clock_increment);
    if (p.target_min_elo != null) el("target-min-elo").value = String(p.target_min_elo);
    if (p.target_max_elo != null) el("target-max-elo").value = String(p.target_max_elo);
    if (p.max_move_time_ms != null) el("max-move-time").value = String(p.max_move_time_ms);
    if (p.move_overhead_ms != null) el("move-overhead").value = String(p.move_overhead_ms);
    if (p.max_sims != null) el("max-sims").value = String(p.max_sims);
    if (p.root_loops != null) el("root-loops").value = String(p.root_loops);
    if (p.leaf_loops != null) el("leaf-loops").value = String(p.leaf_loops);
    if (typeof p.auto_match === "boolean") el("auto-match").checked = p.auto_match;
    if (typeof p.accept_bots === "boolean") el("accept-bots").checked = p.accept_bots;
    if (typeof p.accept_rated === "boolean") el("accept-rated").checked = p.accept_rated;

    for (const btn of document.querySelectorAll(".preset-btn")) {
      btn.classList.toggle("active", btn.dataset.preset === name);
    }
    showFeedback(`Preset "${name}" diterapkan ke form. Klik "Mulai Bot" untuk menjalankan.`, "ok");
  }

  function readBotConfig() {
    const speedRadio = document.querySelector('input[name="match_speed"]:checked');
    const ratedRadio = document.querySelector('input[name="rated_mode"]:checked');
    const allowedSpeeds = Array.from(
      document.querySelectorAll('input[name="allowed_speeds"]:checked')
    ).map((node) => node.value);

    return {
      checkpoint: el("checkpoint-select").value,
      opening_book: el("opening-book").checked,
      book_max_ply: Number(el("book-max-ply").value),
      online_tb: el("online-tb").checked,
      use_cuda_graph: el("use-cuda-graph").checked,
      ponder: el("ponder").checked,
      root_loops: Number(el("root-loops").value),
      leaf_loops: Number(el("leaf-loops").value),
      max_sims: Number(el("max-sims").value),
      max_move_time_ms: Number(el("max-move-time").value),
      move_overhead_ms: Number(el("move-overhead").value),
      auto_match: el("auto-match").checked,
      match_speed: speedRadio ? speedRadio.value : "blitz",
      clock_limit: Number(el("clock-limit").value),
      clock_increment: Number(el("clock-increment").value),
      rated: ratedRadio ? ratedRadio.value === "rated" : true,
      target_min_elo: Number(el("target-min-elo").value),
      target_max_elo: Number(el("target-max-elo").value),
      match_interval: Number(el("match-interval").value),
      match_limit: Number(el("match-limit").value),
      accept_bots: el("accept-bots").checked,
      accept_rated: el("accept-rated").checked,
      allowed_speeds: allowedSpeeds,
    };
  }

  function ensureEmptyLogState() {
    const box = el("log-container");
    if (logCount === 0 && !box.querySelector(".log-empty")) {
      const empty = document.createElement("div");
      empty.className = "log-empty";
      empty.textContent = "Belum ada log. Pilih preset lalu klik Mulai Bot.";
      box.appendChild(empty);
    }
  }

  function appendLogs(entries) {
    if (!entries || entries.length === 0) return;
    const box = el("log-container");
    const empty = box.querySelector(".log-empty");
    if (empty) empty.remove();

    const frag = document.createDocumentFragment();
    for (const item of entries) {
      const div = document.createElement("div");
      div.className = `log-line ${item.level || "info"}`;
      div.textContent = item.text;
      frag.appendChild(div);
      logCount += 1;
      if (item.seq > lastSeq) lastSeq = item.seq;
    }
    box.appendChild(frag);

    while (box.children.length > 600) {
      box.removeChild(box.firstChild);
    }
    if (el("auto-scroll").checked) {
      box.scrollTop = box.scrollHeight;
    }
  }

  function renderStatus(st) {
    const pill = el("bot-state-badge");
    const uptimeEl = el("bot-uptime");
    const startBtn = el("start-bot-btn");
    const stopBtn = el("stop-bot-btn");

    if (st.running) {
      pill.textContent = "ONLINE";
      pill.className = "status-pill online";
      uptimeEl.textContent = `PID ${st.pid} · ${formatUptime(st.uptime_sec)}`;
      startBtn.disabled = true;
      stopBtn.disabled = false;
    } else {
      pill.textContent = "OFFLINE";
      pill.className = "status-pill offline";
      uptimeEl.textContent = "PID -";
      startBtn.disabled = false;
      stopBtn.disabled = true;
    }

    const stats = st.stats || {};
    el("stat-wins").textContent = String(stats.wins || 0);
    el("stat-draws").textContent = String(stats.draws || 0);
    el("stat-losses").textContent = String(stats.losses || 0);

    const activeLink = el("active-game-link");
    const oppEl = el("stat-opponent");
    if (stats.active_game_url) {
      activeLink.href = stats.active_game_url;
      activeLink.hidden = false;
      const oppText = stats.active_opponent ? `vs ${stats.active_opponent} (${stats.active_color || "?"})` : `Game ${stats.active_game_id}`;
      oppEl.textContent = `Live: ${oppText}`;
    } else {
      activeLink.hidden = true;
      oppEl.textContent = st.running ? "Mencari / menunggu game..." : "Menunggu bot dijalankan...";
    }

    if (st.logs && st.logs.length > 0) {
      appendLogs(st.logs);
    } else {
      ensureEmptyLogState();
    }
  }

  async function pollStatus() {
    try {
      const st = await apiJson(`/api/status?since=${lastSeq}`);
      renderStatus(st);
    } catch {
      // ignore transient poll glitch
    }
  }

  function wireEvents() {
    el("refresh-account-btn").addEventListener("click", () => {
      clearFeedback();
      loadAccount();
    });

    el("toggle-token-btn").addEventListener("click", () => {
      const input = el("token-input");
      const btn = el("toggle-token-btn");
      const showing = input.type === "text";
      input.type = showing ? "password" : "text";
      btn.setAttribute("aria-pressed", String(!showing));
      btn.setAttribute("aria-label", showing ? "Tampilkan token" : "Sembunyikan token");
      btn.textContent = showing ? "Lihat" : "Tutup";
    });

    el("token-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const btn = el("save-token-btn");
      const tok = el("token-input").value.trim();
      if (!tok) return;
      btn.disabled = true;
      try {
        const res = await apiJson("/api/token", {
          method: "POST",
          body: JSON.stringify({ token: tok }),
        });
        el("token-input").value = "";
        renderAccount(res.account);
        if (res.ok) {
          showFeedback(`Token tersimpan & terhubung ke akun ${res.account.username}.`, "ok");
          el("token-details").open = false;
        } else {
          showFeedback(res.account.error || "Token tersimpan tetapi gagal diverifikasi.", "error");
        }
      } catch (err) {
        showFeedback(`Gagal menyimpan token: ${err.message}`, "error");
      } finally {
        btn.disabled = false;
      }
    });

    el("upgrade-bot-btn").addEventListener("click", async () => {
      const btn = el("upgrade-bot-btn");
      btn.disabled = true;
      try {
        const res = await apiJson("/api/upgrade-bot", { method: "POST" });
        renderAccount(res.account);
        showFeedback(
          res.already_bot
            ? "Akun ini sudah berstatus BOT."
            : `Sukses! Akun ${res.account.username} sekarang punya lencana BOT ungu.`,
          "ok"
        );
      } catch (err) {
        showFeedback(err.message, "error");
      } finally {
        btn.disabled = false;
      }
    });

    for (const btn of document.querySelectorAll(".preset-btn")) {
      btn.addEventListener("click", () => applyPreset(btn.dataset.preset));
    }

    el("bot-config-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const cfg = readBotConfig();
      if (cfg.target_min_elo > cfg.target_max_elo) {
        showFeedback("Elo minimum tidak boleh lebih besar dari Elo maksimum.", "error");
        el("target-min-elo").focus();
        return;
      }
      if (!cfg.allowed_speeds.length) {
        showFeedback("Pilih minimal 1 speed untuk menerima challenge masuk.", "error");
        return;
      }
      const startBtn = el("start-bot-btn");
      startBtn.disabled = true;
      try {
        const res = await apiJson("/api/start", {
          method: "POST",
          body: JSON.stringify(cfg),
        });
        renderStatus(res.status);
        showFeedback(`Bot berjalan (PID ${res.pid}). Pantau Live Log di kanan.`, "ok");
      } catch (err) {
        startBtn.disabled = false;
        showFeedback(err.message, "error");
      }
    });

    el("stop-bot-btn").addEventListener("click", async () => {
      const btn = el("stop-bot-btn");
      btn.disabled = true;
      try {
        const res = await apiJson("/api/stop", { method: "POST" });
        renderStatus(res.status);
        showFeedback("Bot berhasil dihentikan.", "ok");
      } catch (err) {
        showFeedback(`Gagal menghentikan bot: ${err.message}`, "error");
      } finally {
        pollStatus();
      }
    });

    el("challenge-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const username = el("challenge-username").value.trim();
      if (!username) return;
      const cfg = readBotConfig();
      const btn = el("send-challenge-btn");
      btn.disabled = true;
      try {
        const res = await apiJson("/api/challenge", {
          method: "POST",
          body: JSON.stringify({
            username,
            clock_limit: cfg.clock_limit,
            clock_increment: cfg.clock_increment,
            rated: cfg.rated,
            color: el("challenge-color").value,
          }),
        });
        showFeedback(`Tantangan terkirim ke ${username}: ${res.url || res.id}`, "ok");
      } catch (err) {
        showFeedback(err.message, "error");
      } finally {
        btn.disabled = false;
      }
    });

    el("clear-logs-btn").addEventListener("click", async () => {
      try {
        await apiJson("/api/logs/clear", { method: "POST" });
        el("log-container").innerHTML = "";
        logCount = 0;
        ensureEmptyLogState();
      } catch (err) {
        showFeedback(`Gagal membersihkan log: ${err.message}`, "error");
      }
    });
  }

  async function init() {
    wireEvents();
    ensureEmptyLogState();
    await Promise.all([loadOptions(), loadAccount(), pollStatus()]);
    pollTimer = window.setInterval(pollStatus, 1000);
    window.addEventListener("beforeunload", () => {
      if (pollTimer) window.clearInterval(pollTimer);
    });
  }

  init();
})();
