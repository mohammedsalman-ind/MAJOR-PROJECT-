/* Thin client over the FastAPI service. Paths go through the /api proxy in
   vite.config.js, so nothing here knows or cares what host the backend is on. */

// In development requests go through the /api proxy in vite.config.js.
// In production (Vercel), requests go through the /api proxy defined in vercel.json.
// Alternatively, set VITE_API_URL to an explicit backend URL.
const API = import.meta.env.VITE_API_URL || '/api';

async function json(res) {
  if (!res.ok) {
    let detail = res.statusText
    try { detail = (await res.json()).detail ?? detail } catch { /* not json */ }
    throw new Error(`${res.status} — ${detail}`)
  }
  return res.json()
}

export const getHealth = () => fetch(`${API}/health`).then(json)
export const getModel = () => fetch(`${API}/model`).then(json)
export const getRaces = () => fetch(`${API}/races`).then(json)
export const getTruth = (tag) => fetch(`${API}/races/${tag}/truth`).then(json)
export const getWeather = (tag) => fetch(`${API}/races/${tag}/weather`).then(json)
export const getTyres = (tag) => fetch(`${API}/races/${tag}/tyres`).then(json)
export const frameUrl = (tag, file) => `${API}/races/${tag}/frames/${file}`

export const analyseRace = (tag, mode = 'temporal') =>
  fetch(`${API}/predict/frames/${tag}?mode=${mode}`, { method: 'POST' }).then(json)

export function analyseVideo(file, { interval = 1.0, mode = 'raw' } = {}) {
  const body = new FormData()
  body.append('file', file)
  body.append('interval', String(interval))
  body.append('mode', mode)
  return fetch(`${API}/predict/video`, { method: 'POST', body }).then(json)
}

export const getJob = (id) => fetch(`${API}/jobs/${id}`).then(json)
export const getResult = (id) => fetch(`${API}/jobs/${id}/result`).then(json)
export const cancelJob = (id) =>
  fetch(`${API}/jobs/${id}/cancel`, { method: 'POST' }).then(json)

/**
 * Poll a job to completion.
 *
 * Includes retry handling for transient network/cold-start glitches.
 */
export async function waitForJob(id, onProgress, { intervalMs = 500 } = {}) {
  let consecutiveErrors = 0
  for (;;) {
    try {
      const s = await getJob(id)
      consecutiveErrors = 0
      onProgress?.(s)
      if (s.state === 'done') return getResult(id)
      if (s.state === 'failed') throw new Error(s.error || 'analysis failed')
      if (s.state === 'cancelled') throw new Error('cancelled')
    } catch (err) {
      consecutiveErrors++
      // If it's a known job terminal error, rethrow immediately
      if (err.message?.includes('analysis failed') || err.message === 'cancelled') {
        throw err
      }
      // Allow up to 5 consecutive network / cold-start retries before giving up
      if (consecutiveErrors >= 5) {
        throw err
      }
    }
    await new Promise((r) => setTimeout(r, intervalMs))
  }
}

