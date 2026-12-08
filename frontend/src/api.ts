import type { AgentResult, HealthStatus, ModelName, ModelsResponse } from "./types";

const API_BASE = import.meta.env.VITE_API_BASE ?? "http://127.0.0.1:8000";

export async function runAgent(query: string, model: ModelName, maxSteps: number): Promise<AgentResult> {
  const response = await fetch(`${API_BASE}/api/agent/run`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query, model, max_steps: maxSteps }),
  });
  if (!response.ok) {
    const payload = await response.json().catch(() => null);
    throw new Error(payload?.detail ?? `Request failed (${response.status})`);
  }
  return response.json() as Promise<AgentResult>;
}

async function getJson<T>(path: string): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`);
  if (!response.ok) throw new Error(`Backend request failed (${response.status})`);
  return response.json() as Promise<T>;
}

export const getHealth = () => getJson<HealthStatus>("/api/health");
export const getModels = () => getJson<ModelsResponse>("/api/models");
