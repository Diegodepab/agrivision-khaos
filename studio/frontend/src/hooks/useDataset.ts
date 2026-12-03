import { useCallback, useEffect, useState } from 'react'
import { api, DatasetSummary, PageResponse } from '../lib/api'

export interface Filters {
  [key: string]: string | number | undefined
  split?: string
  task_type?: string
  status?: string
  class_name?: string
  source?: string
  search?: string
  page?: number
  page_size?: number
}

export function useDataset(name: string | null) {
  const [summary, setSummary] = useState<DatasetSummary | null>(null)
  const [samples, setSamples] = useState<PageResponse | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const loadSummary = useCallback(async () => {
    if (!name) return
    try {
      const data = await api.datasetSummary(name)
      setSummary(data)
    } catch (e) {
      setError(String(e))
    }
  }, [name])

  const loadSamples = useCallback(async (filters: Filters = {}) => {
    if (!name) return
    setLoading(true)
    try {
      const data = await api.listSamples(name, filters)
      setSamples(data)
    } catch (e) {
      setError(String(e))
    } finally {
      setLoading(false)
    }
  }, [name])

  const refresh = useCallback(async (filters: Filters = {}) => {
    await loadSummary()
    await loadSamples(filters)
  }, [loadSummary, loadSamples])

  useEffect(() => {
    if (name) refresh()
  }, [name, refresh])

  return { summary, samples, loading, error, refresh, loadSamples }
}
