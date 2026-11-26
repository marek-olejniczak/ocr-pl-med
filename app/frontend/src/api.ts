export async function api<Result>(path: string, options: RequestInit = {}): Promise<Result> {
  const response = await fetch(`/api${path}`, options)
  if (!response.ok) {
    const body = await response.json().catch(() => ({}))
    throw new Error(typeof body.detail === 'string' ? body.detail : `Operacja nie powiodła się (${response.status}).`)
  }
  return response.status === 204 ? undefined as Result : response.json()
}

export function json(method: string, body: unknown): RequestInit {
  return { method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }
}