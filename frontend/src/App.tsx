import { useEffect, useState } from "react";
import {
  ArrowDown,
  BookOpen,
  CheckCircle2,
  CircleDot,
  Clock3,
  Database,
  ExternalLink,
  Play,
  Search,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import { getHealth, getModels, runAgent } from "./api";
import type { AgentResult, Candidate, HealthStatus, ModelName, ModelStatus, TraceStep } from "./types";

const MODEL_COPY: Record<ModelName, string> = {
  base: "Base Qwen",
  sft: "SFT",
  ppo: "PPO",
};

function actionLabel(step: TraceStep): string {
  return String(step.action.action ?? "InvalidAction");
}

function safePaperUrl(value?: string): string | null {
  if (!value) return null;
  try {
    const parsed = new URL(value);
    return parsed.protocol === "http:" || parsed.protocol === "https:" ? parsed.href : null;
  } catch {
    return null;
  }
}

function CandidateCard({ candidate, resource, online }: { candidate: Candidate; resource: boolean; online: boolean }) {
  const safeUrl = safePaperUrl(candidate.url);
  return (
    <article className={`paper-card ${resource ? "resource-card" : ""}`}>
      <div className="paper-rank">#{candidate.recommended_rank ?? candidate.rank}</div>
      <div>
        <p className="paper-id">{online ? `${candidate.source ?? candidate.domain} · ${candidate.domain ?? "web"}` : candidate.paper_id}</p>
        <h3>{candidate.title}</h3>
        <p className="candidate-snippet">{online ? candidate.snippet : candidate.abstract}</p>
        {online && (
          <p className="academic-meta">
            {[candidate.authors?.slice(0, 3).join(", "), candidate.publication_year, candidate.venue]
              .filter(Boolean).join(" · ") || "Metadata unavailable"}
            {candidate.citation_count != null ? ` · ${candidate.citation_count} citations` : ""}
          </p>
        )}
        {online && (
          <div className="paper-meta">
            <span>Query used · {candidate.query_used}<br />Search rank · #{candidate.search_rank ?? candidate.rank}{candidate.relevance_level ? ` · ${candidate.relevance_level.replaceAll("_", " ")}` : ""}</span>
            {safeUrl && <a href={safeUrl} target="_blank" rel="noopener noreferrer">{resource ? "Open resource" : "Open paper"} <ExternalLink size={12} /></a>}
          </div>
        )}
      </div>
    </article>
  );
}

function App() {
  const [query, setQuery] = useState("How does proximal policy optimization stabilize language-model agents?");
  const [model, setModel] = useState<ModelName>("base");
  const [maxSteps, setMaxSteps] = useState(4);
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [models, setModels] = useState<ModelStatus[]>([
    { name: "base", available: true },
    { name: "sft", available: true },
    { name: "ppo", available: true },
  ]);
  const [result, setResult] = useState<AgentResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const online = (result?.mode ?? health?.retrieval_mode) === "online";
  const recommendedPapers = result?.final_candidates.filter(
    (candidate) => !online || candidate.candidate_type !== "related_resource",
  ) ?? [];
  const relatedResources = online
    ? result?.final_candidates.filter((candidate) => candidate.candidate_type === "related_resource") ?? []
    : [];

  useEffect(() => {
    Promise.all([getHealth(), getModels()])
      .then(([nextHealth, nextModels]) => {
        setHealth(nextHealth);
        setModels(nextModels.models);
        const selected = nextModels.models.find((item) => item.available);
        if (selected) setModel(selected.name);
      })
      .catch((caught) => setError(caught instanceof Error ? caught.message : "Backend unavailable"));
  }, []);

  async function submit(event: React.FormEvent) {
    event.preventDefault();
    if (!query.trim()) return;
    setLoading(true);
    setError(null);
    try {
      setResult(await runAgent(query.trim(), model, maxSteps));
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "The agent run failed.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand-mark"><BookOpen size={19} /></div>
        <div>
          <p className="eyebrow">RL RESEARCH WORKBENCH</p>
          <h1>Literature Retrieval Agent</h1>
        </div>
        <div className={`mode-pill ${online ? "mode-real" : ""}`}><CircleDot size={14} /> {online ? "Mode: REAL ONLINE" : "Mode: MOCK"}</div>
      </header>

      <main>
        <section className="control-panel">
          <div className="control-copy">
            <span className="section-index">01 / RUN</span>
            <h2>Ask, then inspect every decision.</h2>
            <p>{online ? "Base Qwen3-1.7B chooses search queries; Serper returns live web results that are screened and ranked for academic sources." : "The mock path exercises the same API and structured trace without loading a checkpoint or spending search credits."}</p>
            <div className="service-strip"><span>Model · {online ? "Base Qwen3-1.7B" : "Mock policy"}</span><span>Search · {online ? "Serper" : "Local mock"}</span></div>
          </div>
          <form onSubmit={submit} className="run-form">
            <label className="query-field">
              <span>Scientific question or claim</span>
              <textarea value={query} onChange={(event) => setQuery(event.target.value)} rows={4} />
            </label>
            <div className="form-row">
              <label>
                <span>Model</span>
                <select value={model} onChange={(event) => setModel(event.target.value as ModelName)}>
                  {models.map((item) => <option key={item.name} value={item.name} disabled={!item.available}>{MODEL_COPY[item.name]}{item.available ? "" : ` — ${item.reason ?? "unavailable"}`}</option>)}
                </select>
              </label>
              <label>
                <span>Max steps</span>
                <input type="number" min={1} max={20} value={maxSteps} onChange={(event) => setMaxSteps(Number(event.target.value))} />
              </label>
              <button type="submit" disabled={loading || !query.trim()}>
                {loading ? <Sparkles className="spin" size={17} /> : <Play size={17} fill="currentColor" />}
                {loading ? "Running…" : "Run agent"}
              </button>
            </div>
            {error && <p className="error-message">{error}</p>}
          </form>
        </section>

        {result?.query_plan && (
          <section className="query-plan-section">
            <div className="section-heading"><div><span className="section-index">02 / QUERY UNDERSTANDING</span><h2>Structured research plan</h2></div></div>
            <div className="query-plan-grid">
              <div><span>Research intent</span><strong>{result.query_plan.research_intent}</strong></div>
              <div><span>Core concepts</span><p>{result.query_plan.core_concepts.join(" · ") || "Not separately identified"}</p></div>
              <div><span>Methods</span><p>{result.query_plan.methods.join(" · ") || "Not specified"}</p></div>
              <div><span>Datasets / domains</span><p>{[...result.query_plan.datasets, ...result.query_plan.domains].join(" · ") || "Not specified"}</p></div>
              <div><span>Time / venue constraints</span><p>{[...result.query_plan.time_constraints, ...result.query_plan.venue_constraints].join(" · ") || "None specified"}</p></div>
              <div><span>Other constraints</span><p>{result.query_plan.other_constraints.join(" · ") || "None specified"}</p></div>
              <div className="plan-subqueries"><span>Planned subqueries</span><p>{result.query_plan.subqueries.join("  /  ")}</p></div>
            </div>
          </section>
        )}

        <section className="workspace-grid">
          <div className="trajectory-section">
            <div className="section-heading">
              <div><span className="section-index">02 / TRACE</span><h2>Agent trajectory</h2></div>
              {result && <span className="run-state"><CheckCircle2 size={15} /> {result.terminated ? "Terminated" : "Step limit reached"}</span>}
            </div>

            {!result ? (
              <div className="empty-trace">
                <div className="flow-preview">
                  <span><Search size={16} /> Search</span><ArrowDown size={14} /><span><Database size={16} /> Candidates</span><ArrowDown size={14} /><span><ShieldCheck size={16} /> Stop</span>
                </div>
                <p>Run a query to replace this flow preview with the environment’s real step-by-step trace.</p>
              </div>
            ) : (
              <div className="trace-list">
                {result.trajectory.map((step, index) => (
                  <article className="trace-card" key={`${step.step}-${index}`}>
                    <div className="trace-rail"><span>{String(index + 1).padStart(2, "0")}</span>{index < result.trajectory.length - 1 && <i />}</div>
                    <div className="trace-body">
                      <div className="trace-title">
                        <div><span className={`action-badge action-${actionLabel(step).toLowerCase()}`}>{actionLabel(step)}</span><h3>{String(step.action.query ?? step.action.paper_id ?? "Finalize candidate set")}</h3></div>
                        {online ? <strong className="neutral">NEUTRAL</strong> : <strong className={step.reward >= 0 ? "positive" : "negative"}>{step.reward >= 0 ? "+" : ""}{step.reward.toFixed(3)}</strong>}
                      </div>
                      <div className="trace-columns">
                        <div><span>Model output</span><pre>{step.raw_action_text || "(empty)"}</pre>{step.parse_error && <small className="parse-error">Parse error · {step.parse_error}</small>}</div>
                        <div><span>Action & tool observation</span><pre>{JSON.stringify(step.action, null, 2)}</pre><p>{String(step.observation.message ?? "Environment updated")}</p>{online && <small>Serper results · {String(step.observation.results_count ?? 0)} · Candidates added · {String(step.observation.candidates_added ?? 0)}</small>}<small>Budget · {Object.entries(step.remaining_budget).map(([key, value]) => `${key} ${value}`).join(" · ")}</small></div>
                      </div>
                    </div>
                  </article>
                ))}
              </div>
            )}
          </div>

          <aside className="stats-panel">
            <span className="section-index">03 / RUN STATS</span>
            <h2>Operational metrics</h2>
            <div className="stats-grid">
              {[
                ["Steps", result?.metrics.steps ?? "—"],
                ["Searches", result?.metrics.searches ?? "—"],
                [online ? "Academic API calls" : "Reads", online ? Number(result?.metrics.serper_requests ?? 0) + Number(result?.metrics.openalex_requests ?? 0) : result?.metrics.reads ?? "—"],
                [online ? "Candidates" : "Invalid", online ? result?.metrics.candidate_count ?? "—" : result?.metrics.invalid_action_count ?? "—"],
              ].map(([label, value]) => <div key={label}><span>{label}</span><strong>{value}</strong></div>)}
            </div>
            {online ? <div className="reward-total neutral-total"><span>Invalid retries</span><strong>{result?.metrics.invalid_retry_count ?? "—"} / 1</strong></div> : <div className="reward-total"><span>Environment reward</span><strong>{result ? Number(result.metrics.total_environment_reward).toFixed(3) : "—"}</strong></div>}
            <div className="latency"><Clock3 size={15} /><span>{result ? `${result.latency_ms.toFixed(1)} ms local latency` : "Awaiting first run"}</span></div>
            {online && result?.cost_metrics && <div className="latency"><Database size={15} /><span>Tokens · {result.cost_metrics.model_input_tokens ?? "unavailable"} in / {result.cost_metrics.model_output_tokens ?? "unavailable"} out</span></div>}
            <div className="truth-note"><ShieldCheck size={17} /><p><strong>No fabricated benchmark score.</strong> Online runs intentionally omit Recall, MRR, and success because no qrels are available.</p></div>
          </aside>
        </section>

        <section className="candidates-section">
          <div className="section-heading"><div><span className="section-index">04 / EVIDENCE</span><h2>Recommended Papers</h2></div><span className="paper-count">{recommendedPapers.length} papers</span></div>
          {!result ? <div className="candidate-empty">Candidate papers will appear after a retrieval action.</div> : recommendedPapers.length === 0 ? <div className="candidate-empty">No paper results found in this run.</div> : (
            <div className="candidate-grid">{recommendedPapers.map((candidate) => <CandidateCard key={candidate.id ?? candidate.paper_id} candidate={candidate} resource={false} online={online} />)}</div>
          )}
        </section>

        {online && result && (
          <section className="candidates-section resources-section">
            <div className="section-heading"><div><span className="section-index">05 / RELATED WEB</span><h2>Related Resources</h2></div><span className="paper-count resource-count">{relatedResources.length} resources</span></div>
            {relatedResources.length === 0 ? <div className="candidate-empty compact-empty">No additional resources.</div> : (
              <div className="candidate-grid">{relatedResources.map((candidate) => <CandidateCard key={candidate.id ?? candidate.url} candidate={candidate} resource online />)}</div>
            )}
          </section>
        )}
      </main>
      <footer><span>Qwen3 · structured AgentAction · {online ? "OnlineLiteratureEnvironment" : "LiteratureEnvironment"}</span><span>Online, benchmark, and training paths are isolated by design.</span></footer>
    </div>
  );
}

export default App;
