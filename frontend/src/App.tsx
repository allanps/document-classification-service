import { useEffect, useMemo, useState } from "react";
import {
  classifyDocument,
  clearToken,
  explainDocument,
  fetchCategories,
  fetchReady,
  getStoredToken,
  login,
  storeToken,
} from "@/lib/api";
import type { CategoriesResponse, ClassifyResponse, ExplainResponse, ReadyResponse } from "@/lib/types";

const EXAMPLES = [
  {
    title: "Space",
    text: "NASA launched a new probe toward the outer solar system this week.",
  },
  {
    title: "Sport",
    text: "Sprinter Michelle Collins has lodged an appeal against her eight-year doping ban with the North American Court of Arbitration for Sport.",
  },
  {
    title: "Out of distribution",
    text: "This is a text with nothing to do with any common topic at all.",
  },
];

function StatusDot({ ready }: { ready: ReadyResponse | null }) {
  const online = ready?.model_loaded === true;
  const tone = online ? "bg-accent shadow-glow" : "bg-alert";
  const label = online ? "model ready" : "model not ready";
  return (
    <div className="flex items-center gap-2 font-mono text-xs uppercase tracking-[0.18em] text-ink-mute">
      <span className={`h-2 w-2 rounded-full ${tone}`} aria-hidden="true" />
      <span>{label}</span>
    </div>
  );
}

function LabelBadge({ label, isOod }: { label: string; isOod: boolean }) {
  return (
    <span
      className={`inline-flex rounded-full px-3 py-1 font-mono text-sm ${
        isOod ? "bg-alert/15 text-alert" : "bg-accent/10 text-accent"
      }`}
    >
      {label}
    </span>
  );
}

export default function App() {
  const [ready, setReady] = useState<ReadyResponse | null>(null);
  const [categories, setCategories] = useState<CategoriesResponse | null>(null);
  const [username, setUsername] = useState("demo");
  const [password, setPassword] = useState("demo");
  const [authenticated, setAuthenticated] = useState(Boolean(getStoredToken()));
  const [authRequired, setAuthRequired] = useState<boolean | null>(null);
  const [documentText, setDocumentText] = useState(EXAMPLES[0].text);
  const [result, setResult] = useState<ClassifyResponse | null>(null);
  const [explain, setExplain] = useState<ExplainResponse | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    void (async () => {
      try {
        setReady(await fetchReady());
        setCategories(await fetchCategories());
      } catch (err) {
        setError(err instanceof Error ? err.message : "Failed to reach API");
      }
    })();
  }, []);

  const categoryLine = useMemo(() => {
    if (!categories) return "";
    return [...categories.categories, categories.out_of_distribution_label].join(" · ");
  }, [categories]);

  async function handleLogin(event: React.FormEvent) {
    event.preventDefault();
    setError(null);
    setBusy(true);
    try {
      const token = await login(username, password);
      storeToken(token.access_token);
      setAuthenticated(true);
      setAuthRequired(true);
    } catch (err) {
      const message = err instanceof Error ? err.message : "Login failed";
      setError(message);
    } finally {
      setBusy(false);
    }
  }

  async function handleClassify() {
    setError(null);
    setBusy(true);
    setResult(null);
    setExplain(null);
    try {
      setResult(await classifyDocument(documentText));
      setAuthenticated(true);
      setAuthRequired(true);
    } catch (err) {
      const apiErr = err as Error & { status?: number; code?: string };
      if (apiErr.status === 401) {
        setAuthRequired(true);
        setAuthenticated(false);
        clearToken();
      }
      setError(apiErr.message);
    } finally {
      setBusy(false);
    }
  }

  async function handleExplain() {
    setError(null);
    setBusy(true);
    setExplain(null);
    try {
      setExplain(await explainDocument(documentText));
      setAuthenticated(true);
      setAuthRequired(true);
    } catch (err) {
      const apiErr = err as Error & { status?: number; code?: string };
      if (apiErr.status === 401) {
        setAuthRequired(true);
        setAuthenticated(false);
        clearToken();
      }
      setError(apiErr.message);
    } finally {
      setBusy(false);
    }
  }

  function handleLogout() {
    clearToken();
    setAuthenticated(false);
    setResult(null);
    setExplain(null);
  }

  const showLogin = authRequired === true && !authenticated;

  return (
    <div className="mx-auto flex min-h-screen max-w-6xl flex-col gap-8 px-6 py-10">
      <header className="flex flex-col gap-4 border-b border-white/10 pb-6 md:flex-row md:items-end md:justify-between">
        <div>
          <p className="font-mono text-xs uppercase tracking-[0.28em] text-accent">Trellis Demo</p>
          <h1 className="mt-2 text-3xl font-semibold tracking-tight">Document Classification Console</h1>
          <p className="mt-2 max-w-2xl text-sm text-ink-mute">
            REST API with JWT auth, OOD rejection, and MCP-compatible explain signals.
          </p>
        </div>
        <StatusDot ready={ready} />
      </header>

      {showLogin ? (
        <section className="mx-auto w-full max-w-md rounded-2xl border border-white/10 bg-ink-soft/80 p-6 shadow-glow backdrop-blur">
          <h2 className="text-lg font-medium">Sign in</h2>
          <p className="mt-1 text-sm text-ink-mute">Demo credentials unlock the protected classification routes.</p>
          <form className="mt-5 space-y-4" onSubmit={handleLogin}>
            <label className="block text-sm">
              <span className="text-ink-mute">Username</span>
              <input
                className="mt-1 w-full rounded-xl border border-white/10 bg-ink px-3 py-2 outline-none ring-accent/40 focus:ring-2"
                value={username}
                onChange={(e) => setUsername(e.target.value)}
                autoComplete="username"
              />
            </label>
            <label className="block text-sm">
              <span className="text-ink-mute">Password</span>
              <input
                type="password"
                className="mt-1 w-full rounded-xl border border-white/10 bg-ink px-3 py-2 outline-none ring-accent/40 focus:ring-2"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                autoComplete="current-password"
              />
            </label>
            <button
              type="submit"
              disabled={busy}
              className="w-full rounded-xl bg-accent px-4 py-2 font-medium text-ink transition hover:bg-accent-dim disabled:opacity-60"
            >
              {busy ? "Signing in…" : "Get token"}
            </button>
          </form>
        </section>
      ) : null}

      <main className="grid gap-6 lg:grid-cols-[1.2fr_0.8fr]">
        <section className="rounded-2xl border border-white/10 bg-ink-soft/70 p-6 backdrop-blur">
          <div className="flex flex-wrap gap-2">
            {EXAMPLES.map((example) => (
              <button
                key={example.title}
                type="button"
                onClick={() => setDocumentText(example.text)}
                className="rounded-full border border-white/10 px-3 py-1 text-xs text-ink-mute transition hover:border-accent/40 hover:text-accent"
              >
                {example.title}
              </button>
            ))}
          </div>
          <textarea
            className="mt-4 min-h-[220px] w-full resize-y rounded-2xl border border-white/10 bg-ink px-4 py-3 font-mono text-sm leading-6 outline-none ring-accent/30 focus:ring-2"
            value={documentText}
            onChange={(e) => setDocumentText(e.target.value)}
            placeholder="Paste a document to classify…"
          />
          <div className="mt-4 flex flex-wrap gap-3">
            <button
              type="button"
              onClick={handleClassify}
              disabled={busy || !documentText.trim()}
              className="rounded-xl bg-accent px-4 py-2 font-medium text-ink transition hover:bg-accent-dim disabled:opacity-60"
            >
              Classify
            </button>
            <button
              type="button"
              onClick={handleExplain}
              disabled={busy || !documentText.trim()}
              className="rounded-xl border border-white/10 px-4 py-2 font-medium transition hover:border-accent/40 hover:text-accent disabled:opacity-60"
            >
              Explain
            </button>
            {authenticated ? (
              <button
                type="button"
                onClick={handleLogout}
                className="rounded-xl px-4 py-2 text-sm text-ink-mute transition hover:text-white"
              >
                Sign out
              </button>
            ) : null}
          </div>
          {error ? <p className="mt-4 text-sm text-alert">{error}</p> : null}
        </section>

        <aside className="space-y-6">
          <section className="rounded-2xl border border-white/10 bg-ink-soft/70 p-6 backdrop-blur">
            <h2 className="font-mono text-xs uppercase tracking-[0.18em] text-ink-mute">Result</h2>
            {result ? (
              <div className="mt-4 space-y-3">
                <LabelBadge label={result.label} isOod={result.is_ood} />
                <p className="text-sm text-ink-mute">{result.message}</p>
                <dl className="grid grid-cols-2 gap-3 text-sm">
                  <div>
                    <dt className="text-ink-mute">Confidence</dt>
                    <dd className="font-mono">{result.confidence.toFixed(4)}</dd>
                  </div>
                  <div>
                    <dt className="text-ink-mute">OOD</dt>
                    <dd className="font-mono">{result.is_ood ? "true" : "false"}</dd>
                  </div>
                  <div className="col-span-2">
                    <dt className="text-ink-mute">Model</dt>
                    <dd className="font-mono text-xs">{result.model_version}</dd>
                  </div>
                </dl>
              </div>
            ) : (
              <p className="mt-4 text-sm text-ink-mute">Run a classification to see the predicted label.</p>
            )}
          </section>

          <section className="rounded-2xl border border-white/10 bg-ink-soft/70 p-6 backdrop-blur">
            <h2 className="font-mono text-xs uppercase tracking-[0.18em] text-ink-mute">Agent view</h2>
            {explain ? (
              <div className="mt-4 space-y-4">
                <div className="flex items-center gap-2">
                  <LabelBadge label={explain.label} isOod={explain.is_ood} />
                  <span className="text-xs text-ink-mute">in-domain: {explain.in_domain_label}</span>
                </div>
                <div>
                  <p className="text-xs uppercase tracking-[0.18em] text-ink-mute">Top scores</p>
                  <ul className="mt-2 space-y-1 font-mono text-xs">
                    {explain.top_scores.map((row) => (
                      <li key={row.label} className="flex justify-between gap-4">
                        <span>{row.label}</span>
                        <span>{row.probability.toFixed(4)}</span>
                      </li>
                    ))}
                  </ul>
                </div>
                <div>
                  <p className="text-xs uppercase tracking-[0.18em] text-ink-mute">OOD signals</p>
                  <dl className="mt-2 grid grid-cols-1 gap-2 font-mono text-xs">
                    <div className="flex justify-between"><dt>max_probability</dt><dd>{explain.signals.max_probability.toFixed(4)}</dd></div>
                    <div className="flex justify-between"><dt>margin</dt><dd>{explain.signals.margin.toFixed(4)}</dd></div>
                    <div className="flex justify-between"><dt>entropy</dt><dd>{explain.signals.normalized_entropy.toFixed(4)}</dd></div>
                  </dl>
                </div>
              </div>
            ) : (
              <p className="mt-4 text-sm text-ink-mute">Explain mirrors the MCP tool for auditing agent decisions.</p>
            )}
          </section>

          {categoryLine ? (
            <section className="rounded-2xl border border-white/10 bg-ink-soft/70 p-6 backdrop-blur">
              <h2 className="font-mono text-xs uppercase tracking-[0.18em] text-ink-mute">Categories</h2>
              <p className="mt-3 text-xs leading-6 text-ink-mute">{categoryLine}</p>
            </section>
          ) : null}
        </aside>
      </main>
    </div>
  );
}
