import { useEffect, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { api, SampleDetail } from './lib/api'
import { useTheme } from './hooks/useTheme'
import { useToast } from './hooks/useToast'
import { useDataset, Filters } from './hooks/useDataset'
import Sidebar from './components/Sidebar'
import Toolbar from './components/Toolbar'
import SampleGrid from './components/SampleGrid'
import ImageViewer from './components/ImageViewer'
import Inspector from './components/Inspector'
import ExportPanel from './components/ExportPanel'

export default function App() {
  const { t } = useTranslation()
  const { theme, toggle } = useTheme()
  const { toasts, push } = useToast()
  const [datasets, setDatasets] = useState<string[]>([])
  const [selectedDataset, setSelectedDataset] = useState<string | null>(null)
  const [selectedSample, setSelectedSample] = useState<string | null>(null)
  const [filters, setFilters] = useState<Filters>({})
  const [detail, setDetail] = useState<SampleDetail | null>(null)
  const [view, setView] = useState<'browse' | 'export'>('browse')
  const { summary, samples, loading, loadSamples } = useDataset(selectedDataset)

  useEffect(() => {
    api.listDatasets().then(setDatasets).catch((e) => push(String(e), 'error'))
  }, [push])

  // Load full detail for the selected sample (drives the image viewer).
  useEffect(() => {
    if (!selectedDataset || !selectedSample) {
      setDetail(null)
      return
    }
    api.sampleDetail(selectedDataset, selectedSample)
      .then(setDetail)
      .catch((e) => push(String(e), 'error'))
  }, [selectedDataset, selectedSample, push])

  const onFilterChange = (next: Filters) => {
    setFilters(next)
    loadSamples(next)
  }

  const onCuration = async (status: 'kept' | 'review' | 'removed') => {
    if (!selectedDataset || !selectedSample) return
    try {
      await api.setCuration(selectedDataset, selectedSample, status)
      push(t(`toast.${status === 'kept' ? 'kept' : status === 'removed' ? 'removed' : 'reviewed'}`), 'success')
      await loadSamples(filters)
      setDetail(await api.sampleDetail(selectedDataset, selectedSample))
    } catch (e) {
      push(String(e), 'error')
    }
  }

  return (
    <div className="app fade-in">
      <header className="app-header">
        <h1 style={{ fontSize: 18, fontWeight: 700 }}>{t('app.title')}</h1>
        <span style={{ fontSize: 12, color: 'var(--color-text-muted)' }}>{t('app.subtitle')}</span>
        <div style={{ flex: 1 }} />
        {selectedDataset && (
          <nav style={{ display: 'flex', gap: 4, marginRight: 12 }}>
            <button
              className={`btn btn-ghost ${view === 'browse' ? 'active' : ''}`}
              style={view === 'browse' ? { background: 'var(--color-bg)' } : undefined}
              onClick={() => setView('browse')}
            >
              {t('nav.datasets')}
            </button>
            <button
              className={`btn btn-ghost ${view === 'export' ? 'active' : ''}`}
              style={view === 'export' ? { background: 'var(--color-bg)' } : undefined}
              onClick={() => setView('export')}
            >
              {t('nav.export')}
            </button>
          </nav>
        )}
        <button className="theme-toggle" onClick={toggle} title={t(`theme.${theme}`)}>
          {theme === 'light' ? '🌙' : '☀️'}
        </button>
      </header>

      <aside className="app-sidebar slide-in">
        <Sidebar
          datasets={datasets}
          selected={selectedDataset}
          onSelect={setSelectedDataset}
          summary={summary}
        />
      </aside>

      <main className="app-main">
        {selectedDataset ? (
          view === 'export' ? (
            <ExportPanel datasetName={selectedDataset} onToast={push} />
          ) : (
            <>
              <Toolbar filters={filters} onChange={onFilterChange} />
              {detail && <ImageViewer sample={detail} />}
              <div style={{ marginTop: 24 }}>
                <SampleGrid
                  samples={samples?.items ?? []}
                  loading={loading}
                  selected={selectedSample}
                  datasetName={selectedDataset}
                  onSelect={setSelectedSample}
                />
              </div>
            </>
          )
        ) : (
          <div style={{ textAlign: 'center', marginTop: 80, color: 'var(--color-text-muted)' }}>
            <p style={{ fontSize: 48 }}>🌿</p>
            <p>{datasets.length ? t('sidebar.datasets') : t('empty')}</p>
          </div>
        )}
      </main>

      <aside className="app-inspector slide-in">
        {selectedDataset && selectedSample ? (
          <Inspector
            datasetName={selectedDataset}
            sampleId={selectedSample}
            onCuration={onCuration}
          />
        ) : (
          <div style={{ color: 'var(--color-text-muted)', textAlign: 'center', marginTop: 40 }}>
            {t('inspector.title')}
          </div>
        )}
      </aside>

      {toasts.map((toast) => (
        <div key={toast.id} className="toast">
          {toast.message}
        </div>
      ))}
    </div>
  )
}

