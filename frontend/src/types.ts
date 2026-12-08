export type ModelName = "base" | "sft" | "ppo";

export interface TraceStep {
  step: number;
  state_summary: Record<string, unknown>;
  action: Record<string, unknown>;
  raw_action_text: string;
  observation: Record<string, unknown>;
  reward: number;
  remaining_budget: Record<string, number>;
  valid_action: boolean;
  raw_model_outputs?: string[];
  parse_error?: string | null;
  retry_count?: number;
}

export interface Candidate {
  paper_id?: string;
  id?: string;
  title: string;
  abstract?: string;
  url?: string;
  snippet?: string;
  source?: string;
  domain?: string;
  rank: number;
  query_used?: string;
  best_rank?: number;
  candidate_type?: "paper" | "related_resource";
  search_rank?: number;
  recommended_rank?: number;
  authors?: string[];
  publication_year?: number | null;
  venue?: string | null;
  citation_count?: number | null;
  relevance_score?: number | null;
  relevance_level?: string | null;
  final_score?: number | null;
}

export interface QueryPlan {
  original_query: string;
  research_intent: string;
  core_concepts: string[];
  methods: string[];
  datasets: string[];
  domains: string[];
  time_constraints: string[];
  venue_constraints: string[];
  other_constraints: string[];
  subqueries: string[];
}

export interface AgentResult {
  query: string;
  model: ModelName;
  mode: "mock" | "online" | "scifact" | string;
  success: null;
  terminated: boolean;
  trajectory: TraceStep[];
  final_candidates: Candidate[];
  metrics: Record<string, number | null>;
  latency_ms: number;
  query_plan?: QueryPlan | null;
  query_plan_diagnostics?: {
    planner_valid: boolean;
    planner_fallback_used: boolean;
    planner_parse_error?: string | null;
    planner_raw_output_chars: number;
    planner_json_extraction?: string | null;
  } | null;
  result_groups?: Array<{ id: string; label: string; candidate_ids: string[] }> | null;
  cost_metrics?: Record<string, number | null> | null;
}

export interface HealthStatus {
  status: "ok";
  model_mode: string;
  retrieval_mode?: string;
  base_model_loaded?: boolean;
  serper_configured?: boolean;
  academic_backends?: Record<string, boolean>;
}

export interface ModelStatus {
  name: ModelName;
  available: boolean;
  reason?: string;
}

export interface ModelsResponse {
  mode: string;
  models: ModelStatus[];
}
