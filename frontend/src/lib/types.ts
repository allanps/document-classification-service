export interface ClassifyResponse {
  message: string;
  label: string;
  confidence: number;
  is_ood: boolean;
  model_version: string;
}

export interface ExplainResponse {
  label: string;
  in_domain_label: string;
  is_ood: boolean;
  confidence: number;
  model_version: string;
  top_scores: Array<{ label: string; probability: number }>;
  signals: {
    max_probability: number;
    margin: number;
    normalized_entropy: number;
  };
}

export interface ReadyResponse {
  status: string;
  model_loaded: boolean;
  model_version: string | null;
  backend: string;
}

export interface CategoriesResponse {
  categories: string[];
  out_of_distribution_label: string;
}

export interface ApiError {
  error: {
    code: string;
    message: string;
    request_id: string;
  };
}

export interface TokenResponse {
  access_token: string;
  token_type: string;
  expires_in: number;
}
