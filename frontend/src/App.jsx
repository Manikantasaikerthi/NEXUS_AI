import { useEffect, useRef, useState } from "react";

export default function App() {
  const isPopup = new URLSearchParams(window.location.search).get("popup") === "1";
  const [tab, setTab] = useState("workspace");
  const [models, setModels] = useState([]);
  const [selectedModel, setSelectedModel] = useState("instruct");
  const [maxTokens, setMaxTokens] = useState(160);
  const [useWebSearch, setUseWebSearch] = useState(true);

  const [input, setInput] = useState("");
  const [messages, setMessages] = useState([]);
  const [loading, setLoading] = useState(false);

  const [docs, setDocs] = useState([]);
  const [uploading, setUploading] = useState(false);
  const [recording, setRecording] = useState(false);
  const [metrics, setMetrics] = useState(null);

  // Account Settings state
  const [account, setAccount] = useState({
    wake_keywords: ["hey nexus", "open nexus"],
    require_owner_voice: false,
    clap_trigger_enabled: true,
    speaker_threshold: 0.88,
    muted: false,
    voice_enrolled: false,
    trigger_running: false,
    last_trigger: null,
  });
  const [keywordsText, setKeywordsText] = useState("hey nexus, open nexus");
  const [enrolRecording, setEnrolRecording] = useState(false);
  const [accountMsg, setAccountMsg] = useState("");

  const fileInputRef = useRef(null);
  const voiceFileInputRef = useRef(null);
  const mediaRecorderRef = useRef(null);
  const enrolRecorderRef = useRef(null);
  const audioChunksRef = useRef([]);
  const enrolChunksRef = useRef([]);

  async function refreshMetrics() {
    try {
      const res = await fetch("/api/metrics");
      if (res.ok) setMetrics(await res.json());
    } catch {
      // Backend may be starting.
    }
  }

  async function refreshDocs() {
    try {
      const res = await fetch("/api/docs");
      if (res.ok) {
        const data = await res.json();
        setDocs(data.docs || []);
      }
    } catch {
      // Ignore transient errors.
    }
  }

  async function refreshAccount() {
    try {
      const res = await fetch("/api/account/settings");
      if (res.ok) {
        const data = await res.json();
        setAccount(data);
        setKeywordsText((data.wake_keywords || []).join(", "));
        if (isPopup && data.last_interaction) {
          setMessages([
            { role: "user", label: "You (Voice)", text: data.last_interaction.user },
            {
              role: "assistant",
              label: data.last_interaction.model_label,
              text: data.last_interaction.reply,
            },
          ]);
        }
      }
    } catch {
      // Ignore transient errors.
    }
  }

  useEffect(() => {
    fetch("/api/models")
      .then((r) => r.json())
      .then((d) => setModels(d.models || []))
      .catch(() => {});
    refreshDocs();
    refreshMetrics();
    refreshAccount();
  }, []);

  async function sendText(promptText) {
    const text = promptText.trim();
    if (!text || loading) return;

    setMessages((prev) => [...prev, { role: "user", label: "You", text }]);
    setInput("");
    setLoading(true);
    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: text,
          model: selectedModel,
          max_new_tokens: Number(maxTokens),
          use_web_search: useWebSearch,
        }),
      });
      const rawText = await res.text();
      let data = {};
      try {
        data = JSON.parse(rawText);
      } catch {
        data = { detail: rawText };
      }
      if (!res.ok) {
        setMessages((prev) => [
          ...prev,
          { role: "assistant", label: "Error", text: data.detail || `HTTP ${res.status}` },
        ]);
      } else {
        setMessages((prev) => [
          ...prev,
          {
            role: "assistant",
            label: data.model_label || selectedModel,
            text: data.reply,
            sources: data.sources || [],
            imageUrl: data.image_url || null,
          },
        ]);
      }
      refreshMetrics();
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        { role: "assistant", label: "Error", text: String(err) },
      ]);
    } finally {
      setLoading(false);
    }
  }

  async function handleFileUpload(e) {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploading(true);
    try {
      const form = new FormData();
      form.append("file", file);
      const res = await fetch("/api/upload", { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) {
        alert(data.detail || "Upload failed");
      } else {
        setDocs(data.docs || []);
        setMessages((prev) => [
          ...prev,
          {
            role: "assistant",
            label: "Document Store",
            text: `Uploaded '${data.filename}' (${data.chars.toLocaleString()} chars, ${data.chunks} chunks). Ask me anything about it!`,
          },
        ]);
      }
    } finally {
      setUploading(false);
      e.target.value = "";
    }
  }

  async function clearDocs() {
    await fetch("/api/docs", { method: "DELETE" });
    setDocs([]);
  }

  async function toggleMic() {
    if (recording || loading) return;
    setRecording(true);
    setLoading(true);
    try {
      const res = await fetch("/api/voice/mic", { method: "POST" });
      const data = await res.json();
      setRecording(false);
      if (!res.ok) {
        setMessages((prev) => [
          ...prev,
          { role: "assistant", label: "NEXUS Security", text: data.detail || "Voice rejected." },
        ]);
        setLoading(false);
        return;
      }
      if (data.transcript) {
        setLoading(false);
        await sendText(data.transcript);
      } else {
        setMessages((prev) => [
          ...prev,
          { role: "assistant", label: "NEXUS Voice", text: "I did not catch that. Please try again." },
        ]);
        setLoading(false);
      }
    } catch (err) {
      setRecording(false);
      setLoading(false);
      setMessages((prev) => [
        ...prev,
        { role: "assistant", label: "Error", text: `Mic error: ${err}` },
      ]);
    }
  }

  async function saveAccountSettings(overrides = {}) {
    const payload = {
      wake_keywords: keywordsText
        .split(",")
        .map((k) => k.trim())
        .filter(Boolean),
      require_owner_voice: account.require_owner_voice,
      clap_trigger_enabled: account.clap_trigger_enabled,
      speaker_threshold: Number(account.speaker_threshold),
      muted: account.muted,
      ...overrides,
    };
    const res = await fetch("/api/account/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (res.ok) {
      const data = await res.json();
      setAccount(data);
      setKeywordsText((data.wake_keywords || []).join(", "));
      setAccountMsg("Settings saved.");
    }
  }

  async function uploadVoiceBlob(blob, filename = "voice.webm") {
    try {
      const form = new FormData();
      form.append("audio", blob, filename);
      const res = await fetch("/api/account/voice", { method: "POST", body: form });
      const rawText = await res.text();
      let data = {};
      try {
        data = JSON.parse(rawText);
      } catch {
        data = { detail: rawText };
      }
      if (!res.ok) {
        setAccountMsg(data.detail || `Voice enrolment failed (HTTP ${res.status}).`);
      } else {
        setAccountMsg("Owner voice profile enrolled (raw audio discarded).");
        await refreshAccount();
      }
    } catch (err) {
      setAccountMsg(`Voice upload error: ${err}`);
    }
  }

  async function enrolViaPcMic() {
    setAccountMsg("Recording 3.5s from PC mic... Speak clearly right now!");
    try {
      const res = await fetch("/api/account/voice/mic", { method: "POST" });
      const data = await res.json();
      if (!res.ok) {
        setAccountMsg(data.detail || "PC mic enrolment failed.");
      } else {
        setAccountMsg("Owner voice profile enrolled from PC mic (raw audio discarded).");
        await refreshAccount();
      }
    } catch (err) {
      setAccountMsg(`PC mic error: ${err}`);
    }
  }

  async function handleVoiceFileUpload(e) {
    const file = e.target.files?.[0];
    if (!file) return;
    await uploadVoiceBlob(file, file.name);
    e.target.value = "";
  }

  async function toggleEnrolMic() {
    if (enrolRecording && enrolRecorderRef.current) {
      enrolRecorderRef.current.stop();
      setEnrolRecording(false);
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const recorder = new MediaRecorder(stream);
      enrolChunksRef.current = [];
      recorder.ondataavailable = (ev) => {
        if (ev.data.size > 0) enrolChunksRef.current.push(ev.data);
      };
      recorder.onstop = async () => {
        stream.getTracks().forEach((t) => t.stop());
        const blob = new Blob(enrolChunksRef.current, { type: "audio/webm" });
        await uploadVoiceBlob(blob, "owner_enrol.webm");
      };
      enrolRecorderRef.current = recorder;
      recorder.start(250);
      setEnrolRecording(true);
      setAccountMsg("Recording owner voice sample... Speak clearly for 3+ seconds, then click Stop.");
    } catch (err) {
      setAccountMsg(`Mic error: ${err}`);
    }
  }

  async function deleteVoiceProfile() {
    await fetch("/api/account/voice", { method: "DELETE" });
    setAccountMsg("Voice profile deleted.");
    refreshAccount();
  }

  async function toggleTriggerService() {
    const url = account.trigger_running ? "/api/trigger/stop" : "/api/trigger/start";
    const res = await fetch(url, { method: "POST" });
    if (res.ok) {
      refreshAccount();
    }
  }

  const sys = metrics?.system;
  const gptEval = metrics?.nexus_10m_eval;
  const adaptEval = metrics?.nexus_adapt_eval;
  const history = metrics?.nexus_10m_history || [];
  const auditLog = metrics?.audit_log || [];

  return (
    <div className="app-shell" style={isPopup ? { gridTemplateColumns: "1fr" } : undefined}>
      {!isPopup && (
      <aside className="sidebar">
        <div className="brand">
          <span>NEXUS AI</span>
          <span className="badge">Local</span>
        </div>

        <button className="btn secondary" onClick={() => setMessages([])}>
          + New Chat
        </button>

        <div className="row" style={{ flexDirection: "column", alignItems: "stretch" }}>
          <button
            className={`nav-btn ${tab === "workspace" ? "active" : ""}`}
            onClick={() => setTab("workspace")}
          >
            AI Workspace
          </button>
          <button
            className={`nav-btn ${tab === "hardware" ? "active" : ""}`}
            onClick={() => {
              setTab("hardware");
              refreshMetrics();
            }}
          >
            Hardware &amp; Benchmarks
          </button>
          <button
            className={`nav-btn ${tab === "account" ? "active" : ""}`}
            onClick={() => {
              setTab("account");
              refreshAccount();
            }}
          >
            Account Settings
          </button>
        </div>

        <div className="side-section">
          <div className="side-title">Capabilities</div>
          <label className="row" style={{ fontSize: 13, cursor: "pointer" }}>
            <input
              type="checkbox"
              checked={useWebSearch}
              onChange={(e) => setUseWebSearch(e.target.checked)}
            />
            Live Web Search (DuckDuckGo)
          </label>
        </div>

        <div className="side-section">
          <div className="row" style={{ justifyContent: "space-between" }}>
            <span className="side-title">Uploaded Docs ({docs.length})</span>
            {docs.length > 0 && (
              <button
                style={{ fontSize: 11, background: "none", border: "none", color: "var(--muted)", cursor: "pointer" }}
                onClick={clearDocs}
              >
                Clear
              </button>
            )}
          </div>
          <button
            className="btn secondary"
            onClick={() => fileInputRef.current?.click()}
            disabled={uploading}
          >
            {uploading ? "Indexing..." : "Upload File (PDF / TXT)"}
          </button>
          {docs.map((d) => (
            <div key={d} className="doc-chip">
              {d}
            </div>
          ))}
        </div>
      </aside>
      )}

      <main className="main-area">
        <header className="topbar">
          <div className="row">
            <select value={selectedModel} onChange={(e) => setSelectedModel(e.target.value)}>
              {models.length > 0 ? (
                models.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.name}
                  </option>
                ))
              ) : (
                <>
                  <option value="instruct">NEXUS-Adapt (Qwen2.5-0.5B + LoRA)</option>
                  <option value="nexus-gpt">NEXUS-GPT-10M (From Scratch)</option>
                </>
              )}
            </select>
            <label style={{ fontSize: 12, color: "var(--muted)" }}>
              Max Tokens: {maxTokens}
              <input
                type="range"
                min="24"
                max="300"
                value={maxTokens}
                onChange={(e) => setMaxTokens(e.target.value)}
                style={{ marginLeft: 8, verticalAlign: "middle" }}
              />
            </label>
          </div>
          <button
            className="btn secondary"
            onClick={() => setTab(tab === "workspace" ? "hardware" : "workspace")}
          >
            {tab === "workspace" ? "View Hardware & Metrics" : "Back to Workspace"}
          </button>
        </header>

        {tab === "workspace" ? (
          <>
            <div className="chat-scroll">
              {messages.length === 0 ? (
                <div className="empty-state">
                  <h2>NEXUS Local AI Platform</h2>
                  <p>
                    Ask real-time questions, upload documents (PDF/TXT/MD/CSV) for grounded Q&amp;A,
                    speak via microphone, generate local images, or launch allowlisted PC apps.
                  </p>
                  <div className="pill-row">
                    {[
                      "What are the latest AI news today?",
                      "Generate an image of a futuristic neon city",
                      "Check my system status",
                      "Open Notepad",
                    ].map((s) => (
                      <button
                        key={s}
                        className="suggestion-pill"
                        onClick={() => sendText(s)}
                      >
                        {s}
                      </button>
                    ))}
                  </div>
                </div>
              ) : (
                messages.map((m, idx) => (
                  <div key={idx} className={`msg ${m.role}`}>
                    <div className="msg-label">{m.label}</div>
                    <div>{m.text}</div>
                    {m.imageUrl && (
                      <img className="gen-img" src={m.imageUrl} alt="Generated by NEXUS" />
                    )}
                    {m.sources && m.sources.length > 0 && (
                      <div className="sources">
                        {m.sources.map((src, i) =>
                          src.startsWith("http") ? (
                            <a
                              key={i}
                              className="source-tag"
                              href={src}
                              target="_blank"
                              rel="noreferrer"
                            >
                              {new URL(src).hostname}
                            </a>
                          ) : (
                            <span key={i} className="source-tag">
                              {src}
                            </span>
                          )
                        )}
                      </div>
                    )}
                  </div>
                ))
              )}
            </div>

            <div className="composer-wrap">
              <form
                className="composer"
                onSubmit={(e) => {
                  e.preventDefault();
                  sendText(input);
                }}
              >
                <input
                  ref={fileInputRef}
                  type="file"
                  accept=".txt,.md,.pdf,.csv,.json,.py,.log"
                  style={{ display: "none" }}
                  onChange={handleFileUpload}
                />
                <button
                  type="button"
                  className="btn secondary"
                  onClick={() => fileInputRef.current?.click()}
                  title="Upload document"
                >
                  + File
                </button>
                <button
                  type="button"
                  className={`btn ${recording ? "recording" : "secondary"}`}
                  onClick={toggleMic}
                  disabled={recording || loading}
                  title="Speak using PC microphone (auto-stops on silence)"
                >
                  {recording ? "Listening..." : "Mic"}
                </button>
                <input
                  type="text"
                  value={input}
                  onChange={(e) => setInput(e.target.value)}
                  placeholder="Ask anything, query uploaded docs, or say 'Generate an image of ...'"
                />
                <button type="submit" className="btn" disabled={loading}>
                  {loading ? "Thinking..." : "Send"}
                </button>
              </form>
            </div>
          </>
        ) : tab === "hardware" ? (
          <div className="hw-page">
            <div className="row" style={{ justifyContent: "space-between" }}>
              <h2 style={{ margin: 0 }}>Hardware, Training Benchmarks &amp; Audit Log</h2>
              <button className="btn secondary" onClick={refreshMetrics}>
                Refresh Metrics
              </button>
            </div>

            {sys && (
              <div className="hw-grid">
                <div className="card">
                  <div className="stat-label">CPU Utilization</div>
                  <div className="stat-val">{sys.cpu_percent}%</div>
                </div>
                <div className="card">
                  <div className="stat-label">System RAM</div>
                  <div className="stat-val">
                    {sys.ram_used_gib} / {sys.ram_total_gib} GiB ({sys.ram_percent}%)
                  </div>
                </div>
                {sys.gpu_name && (
                  <div className="card">
                    <div className="stat-label">{sys.gpu_name}</div>
                    <div className="stat-val">
                      {sys.vram_free_gib} / {sys.vram_total_gib} GiB VRAM Free
                    </div>
                  </div>
                )}
              </div>
            )}

            {gptEval?.test_ppl && (
              <div className="card">
                <strong>Track A — NEXUS-GPT-10M (Trained from Scratch)</strong>
                <div style={{ marginTop: 6, fontSize: 13, color: "var(--muted)" }}>
                  Parameters: {gptEval.parameters?.toLocaleString()} · Held-out Test Tokens:{" "}
                  {gptEval.test_tokens?.toLocaleString()} · Test Loss: {gptEval.test_loss} · Test
                  Perplexity: <strong>{gptEval.test_ppl}</strong> · Peak Eval VRAM:{" "}
                  {gptEval.peak_eval_vram_mib} MiB
                </div>
                {history.length > 0 && (
                  <table>
                    <thead>
                      <tr>
                        <th>Step</th>
                        <th>Train Loss</th>
                        <th>Val Loss</th>
                        <th>Val PPL</th>
                        <th>Throughput (tok/s)</th>
                      </tr>
                    </thead>
                    <tbody>
                      {history.map((h) => (
                        <tr key={h.step}>
                          <td>{h.step}</td>
                          <td>{h.train_loss ?? "-"}</td>
                          <td>{h.val_loss}</td>
                          <td>{h.val_ppl}</td>
                          <td>{h.tok_per_sec ?? "-"}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
              </div>
            )}

            {adaptEval?.trainable_params && (
              <div className="card">
                <strong>Track B — NEXUS-Adapt (LoRA Fine-Tuning)</strong>
                <div style={{ marginTop: 6, fontSize: 13, color: "var(--muted)" }}>
                  Base: {adaptEval.base_model} · Trainable: {adaptEval.trainable_params?.toLocaleString()} /{" "}
                  {adaptEval.total_params?.toLocaleString()} ({adaptEval.trainable_percent}%) · Peak VRAM:{" "}
                  {adaptEval.peak_vram_mib} MiB · Elapsed: {adaptEval.elapsed_sec}s
                </div>
              </div>
            )}

            <div className="card">
              <strong>Security Audit Log (Recent Desktop Actions)</strong>
              {auditLog.length === 0 ? (
                <div style={{ marginTop: 6, fontSize: 13, color: "var(--muted)" }}>
                  No desktop tool actions logged yet.
                </div>
              ) : (
                <table>
                  <thead>
                    <tr>
                      <th>Tool</th>
                      <th>Tier</th>
                      <th>Allowed</th>
                      <th>Outcome</th>
                    </tr>
                  </thead>
                  <tbody>
                    {auditLog.map((entry, idx) => (
                      <tr key={idx}>
                        <td>{entry.tool}</td>
                        <td>Tier {entry.tier}</td>
                        <td>{String(entry.allowed)}</td>
                        <td>{entry.outcome}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </div>
          </div>
        ) : (
          <div className="hw-page">
            <div className="row" style={{ justifyContent: "space-between" }}>
              <h2 style={{ margin: 0 }}>Account Settings — Voice Lock, Wake Keywords &amp; 2-Clap Trigger</h2>
              <span className="badge">
                {account.voice_enrolled ? "Voice Enrolled" : "No Voice Profile"}
              </span>
            </div>

            {accountMsg && (
              <div className="card" style={{ borderColor: "var(--accent)", fontSize: 13 }}>
                {accountMsg}
              </div>
            )}

            <div className="card">
              <strong>1. Owner Voice Profile (Upload or Record)</strong>
              <p style={{ fontSize: 13, color: "var(--muted)", margin: "6px 0 12px" }}>
                Upload a clear speech recording (`.wav`, `.mp3`, `.webm`) or record 3+ seconds below.
                Only an acoustic embedding is saved locally; raw audio is discarded immediately.
                Speaker verification is probabilistic and cannot guarantee identity against replayed or synthetic audio.
              </p>
              <input
                ref={voiceFileInputRef}
                type="file"
                accept=".wav,.mp3,.webm,.ogg,.m4a"
                style={{ display: "none" }}
                onChange={handleVoiceFileUpload}
              />
              <div className="row" style={{ flexWrap: "wrap" }}>
                <button
                  className="btn"
                  onClick={() => voiceFileInputRef.current?.click()}
                >
                  Upload Voice File
                </button>
                <button
                  className={`btn ${enrolRecording ? "recording" : "secondary"}`}
                  onClick={toggleEnrolMic}
                >
                  {enrolRecording ? "Stop & Save Sample" : "Record Browser Mic"}
                </button>
                <button
                  className="btn secondary"
                  onClick={enrolViaPcMic}
                >
                  Record 3.5s via PC Mic
                </button>
                {account.voice_enrolled && (
                  <button className="btn secondary" onClick={deleteVoiceProfile}>
                    Delete Voice Profile
                  </button>
                )}
              </div>

              <label className="row" style={{ marginTop: 14, fontSize: 13, cursor: "pointer" }}>
                <input
                  type="checkbox"
                  checked={account.require_owner_voice}
                  onChange={(e) => {
                    const next = e.target.checked;
                    setAccount((a) => ({ ...a, require_owner_voice: next }));
                  }}
                />
                Only respond to my enrolled voice (reject other speakers)
              </label>

              <label style={{ display: "block", marginTop: 10, fontSize: 12, color: "var(--muted)" }}>
                Match Threshold: {account.speaker_threshold}
                <input
                  type="range"
                  min="0.70"
                  max="0.96"
                  step="0.02"
                  value={account.speaker_threshold}
                  onChange={(e) =>
                    setAccount((a) => ({ ...a, speaker_threshold: Number(e.target.value) }))
                  }
                  style={{ marginLeft: 8, verticalAlign: "middle" }}
                />
              </label>
            </div>

            <div className="card">
              <strong>2. Changeable Wake Keywords &amp; 2-Clap Trigger</strong>
              <p style={{ fontSize: 13, color: "var(--muted)", margin: "6px 0 12px" }}>
                When the laptop trigger listener is active, saying any wake keyword below (verified in your
                voice if enabled) or clapping twice (`2 claps`) opens NEXUS AI immediately.
              </p>

              <label style={{ fontSize: 12, color: "var(--muted)" }}>
                Wake Keywords (comma-separated)
              </label>
              <input
                type="text"
                value={keywordsText}
                onChange={(e) => setKeywordsText(e.target.value)}
                placeholder="hey nexus, open nexus, wake up"
                style={{ marginTop: 6, width: "100%" }}
              />

              <label className="row" style={{ marginTop: 12, fontSize: 13, cursor: "pointer" }}>
                <input
                  type="checkbox"
                  checked={account.clap_trigger_enabled}
                  onChange={(e) =>
                    setAccount((a) => ({ ...a, clap_trigger_enabled: e.target.checked }))
                  }
                />
                Enable 2-Clap Acoustic Trigger (2 sharp claps opens NEXUS)
              </label>

              <label className="row" style={{ marginTop: 8, fontSize: 13, cursor: "pointer" }}>
                <input
                  type="checkbox"
                  checked={account.muted}
                  onChange={(e) => setAccount((a) => ({ ...a, muted: e.target.checked }))}
                />
                Hard Mute Microphone (stops background trigger capture)
              </label>

              <div className="row" style={{ marginTop: 14 }}>
                <button className="btn" onClick={() => saveAccountSettings()}>
                  Save Settings
                </button>
                <button
                  className={`btn ${account.trigger_running ? "recording" : "secondary"}`}
                  onClick={toggleTriggerService}
                >
                  {account.trigger_running ? "Stop Laptop Listener" : "Start Laptop Listener"}
                </button>
              </div>
              {account.last_trigger && (
                <div style={{ marginTop: 8, fontSize: 12, color: "var(--muted)" }}>
                  Last trigger: {account.last_trigger}
                </div>
              )}
            </div>
          </div>
        )}
      </main>
    </div>
  );
}
