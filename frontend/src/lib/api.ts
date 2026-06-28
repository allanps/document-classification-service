import type {
  ApiError,
  CategoriesResponse,
  ClassifyResponse,
  ExplainResponse,
  ReadyResponse,
  TokenResponse,
} from "./types";

const TOKEN_KEY = "trellis_demo_token";

export function getStoredToken(): string | null {
  return sessionStorage.getItem(TOKEN_KEY);
}

export function storeToken(token: string): void {
  sessionStorage.setItem(TOKEN_KEY, token);
}

export function clearToken(): void {
  sessionStorage.removeItem(TOKEN_KEY);
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers);
  if (!headers.has("Content-Type") && init.body) {
    headers.set("Content-Type", "application/json");
  }
  const token = getStoredToken();
  if (token) {
    headers.set("Authorization", `Bearer ${token}`);
  }

  const response = await fetch(path, { ...init, headers });
  const text = await response.text();
  const payload = text ? JSON.parse(text) : null;

  if (!response.ok) {
    const err = payload as ApiError | null;
    const message = err?.error?.message ?? `Request failed (${response.status})`;
    const error = new Error(message) as Error & { status?: number; code?: string };
    error.status = response.status;
    error.code = err?.error?.code;
    throw error;
  }

  return payload as T;
}

export async function fetchReady(): Promise<ReadyResponse> {
  const response = await fetch("/ready");
  const payload = (await response.json()) as ReadyResponse;
  if (!response.ok) {
    return payload;
  }
  return payload;
}

export async function fetchCategories(): Promise<CategoriesResponse> {
  return request<CategoriesResponse>("/v1/categories");
}

export async function login(username: string, password: string): Promise<TokenResponse> {
  return request<TokenResponse>("/auth/token", {
    method: "POST",
    body: JSON.stringify({ username, password }),
  });
}

export async function classifyDocument(documentText: string): Promise<ClassifyResponse> {
  return request<ClassifyResponse>("/v1/classify_document", {
    method: "POST",
    body: JSON.stringify({ document_text: documentText }),
  });
}

export async function explainDocument(
  documentText: string,
  topK = 5,
): Promise<ExplainResponse> {
  return request<ExplainResponse>("/v1/explain_classification", {
    method: "POST",
    body: JSON.stringify({ document_text: documentText, top_k: topK }),
  });
}
