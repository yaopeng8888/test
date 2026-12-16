import { useCallback, useMemo, useRef, useState } from 'react'

export type Mode = 'normal' | 'whisper' | 'breath' | 'sigh' | 'laugh'

export type Track = { id: string; name: string }

export type Clip = {
  id: string
  trackId: string
  role: string
  text: string
  mode: Mode
  start: number
  trimStart: number
  trimEnd: number
  speed: number
  srcDuration: number
  audioId?: string
  url?: string
  seed?: number
  status: 'idle' | 'synth' | 'ready' | 'error'
  error?: string
}

export type Snapshot = { tracks: Track[]; clips: Clip[] }

export const emptySnapshot: Snapshot = { tracks: [], clips: [] }

export const clipDur = (c: Clip) => Math.max(0.1, (c.trimEnd - c.trimStart) / c.speed)

export const audioUrl = (audioId: string) => `/api/audio/${audioId}`

const LIMIT = 80

export function useProjectHistory(initial: Snapshot = emptySnapshot) {
  const [history, setHistory] = useState<{ past: Snapshot[]; present: Snapshot; future: Snapshot[] }>({
    past: [],
    present: initial,
    future: [],
  })
  const latest = useRef(history.present)
  latest.current = history.present

  /** Apply a change. `record=false` merges into the current undo step. */
  const update = useCallback((fn: (s: Snapshot) => Snapshot, record = true) => {
    setHistory((h) => {
      const next = fn(h.present)
      if (next === h.present) return h
      if (!record) return { ...h, present: next }
      return { past: [...h.past.slice(-(LIMIT - 1)), h.present], present: next, future: [] }
    })
  }, [])

  /** Push an explicit snapshot as an undo step (used for focus/blur editing). */
  const pushPast = useCallback((snap: Snapshot) => {
    setHistory((h) => {
      if (snap === h.present) return h
      return { past: [...h.past.slice(-(LIMIT - 1)), snap], present: h.present, future: [] }
    })
  }, [])

  const undo = useCallback(() => {
    setHistory((h) => {
      if (!h.past.length) return h
      return {
        past: h.past.slice(0, -1),
        present: h.past[h.past.length - 1],
        future: [h.present, ...h.future].slice(0, LIMIT),
      }
    })
  }, [])

  const redo = useCallback(() => {
    setHistory((h) => {
      if (!h.future.length) return h
      return {
        past: [...h.past.slice(-(LIMIT - 1)), h.present],
        present: h.future[0],
        future: h.future.slice(1),
      }
    })
  }, [])

  const reset = useCallback((snap: Snapshot) => {
    setHistory({ past: [], present: snap, future: [] })
  }, [])

  return {
    state: history.present,
    canUndo: history.past.length > 0,
    canRedo: history.future.length > 0,
    undo,
    redo,
    update,
    pushPast,
    reset,
    latest,
  }
}

export type ProjectFile = {
  version: 1
  name: string
  savedAt: string
  tracks: Track[]
  clips: Clip[]
}

export function serialize(name: string, s: Snapshot): ProjectFile {
  return {
    version: 1,
    name,
    savedAt: new Date().toISOString(),
    tracks: s.tracks,
    clips: s.clips.map((c) => ({
      ...c,
      // url is derived; don't persist absolute server paths
      url: c.audioId ? audioUrl(c.audioId) : undefined,
    })),
  }
}

export function deserialize(data: any): Snapshot {
  const tracks: Track[] = Array.isArray(data?.tracks) ? data.tracks : []
  const clips: Clip[] = Array.isArray(data?.clips)
    ? data.clips.map((c: any) => ({
        ...c,
        status: c.audioId ? 'ready' : 'idle',
        url: c.audioId ? audioUrl(c.audioId) : undefined,
      }))
    : []
  return { tracks, clips }
}