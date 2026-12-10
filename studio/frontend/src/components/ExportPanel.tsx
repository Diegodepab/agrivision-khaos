import { useEffect, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { api, ExportLayout, ExportPreview, ExportResult } from '../lib/api'

interface Props {
  datasetName: string
  onToast: (message: string, kind: 'success' | 'error') => void
}

const LAYOUTS: ExportLayout[] = ['unified', 'classification', 'detection']

/**
 * Export view: shows what the AgriFed-compatible bundle would contain
 * (preview), lets the operator pick a layout and start the export, then
 * polls the job until it completes and shows the result.
 */
export default function ExportPanel({ datasetName, onToast }: Props) {
  const { t } = useTranslation()
  const [layout, setLayout] = useState<ExportLayout>('unified')
  const [preview, setPreview] = useState<ExportPreview | null>(null)
  const [previewing, setPreviewing] = useState(false)
  const [job, setJob] = useState<ExportResult | null>(null)
  const [exporting, setExporting] = useState(false)

  const loadPreview = async (next: ExportLayout = layout) => {
    setPreviewing(true)
    try {
      setPreview(await api.exportPreview(datasetName, next))
    } catch (e) {
      onToast(String(e), 'error')
    } finally {
      setPreviewing(false)
    }
  }

  useEffect(() => {
    loadPreview(layout)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [datasetName, layout])

  // Poll the job while it runs.
  useEffect(() => {
    if (!job || job.status !== 'running') return
    const timer = setInterval(async () => {
      try {
        const updated = await api.exportJob(datasetName, job.id)
        setJob(updated)
        if (updated.status === 'completed') onToast(t('export.done'), 'success')
        if (updated.status === 'failed') onToast(updated.error ?? t('export.failed'), 'error')
      } catch (e) {
        onToast(String(e), 'error')
      }
    }, 1000)
    return () => clearInterval(timer)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [job, datasetName])

  const startExport = async () => {
    setExporting(true)
    try {
      const started = await api.exportDataset(datasetName, layout)
      setJob(started)
    } catch (e) {
      onToast(String(e), 'error')
    } finally {
      setExporting(false)
    }
  }

  return (
    <div className="fade-in" style={{ maxWidth: 760 }}>
      <h2 style={{ fontSize: 16, fontWeight: 700, marginBottom: 4 }}>{t('export.title')}</h2>
      <p style={{ fontSize: 12, color: 'var(--color-text-muted)', marginBottom: 16 }}>
        {t('export.subtitle')}
      </p>

      <div style={{ display: 'flex', gap: 8, alignItems: 'center', marginBottom: 16 }}>
        <label style={{ fontSize: 12, color: 'var(--color-text-muted)' }}>{t('export.layout')}</label>
        <select
          className="select"
          value={layout}
          onChange={(e) => { setLayout(e.target.value as ExportLayout); setJob(null) }}
        >
          {LAYOUTS.map((l) => (
            <option key={l} value={l}>{t(`export.${l}`)}</option>
          ))}
        </select>
        <button className="btn btn-ghost" onClick={() => loadPreview(layout)} disabled={previewing}>
          {previewing ? t('loading') : t('export.refresh')}
        </button>
        <div style={{ flex: 1 }} />
        <button
          className="btn btn-primary"
          onClick={startExport}
          disabled={exporting || (job?.status === 'running')}
        >
          {exporting ? t('export.exporting') : t('export.run')}
        </button>
      </div>

      {preview && (
        <div className="card" style={{ marginBottom: 16, padding: 16 }}>
          <div style={{ display: 'flex', gap: 24, marginBottom: 12, fontSize: 13 }}>
            <span>
              <strong>{preview.classification_images}</strong> {t('export.classification')}
            </span>
            <span>
              <strong>{preview.detection_images}</strong> {t('export.detection')}
            </span>
            <span>
              <strong>{Object.keys(preview.class_counts).length}</strong> {t('export.classes')}
            </span>
          </div>
          {preview.labels_csv_preview.length > 0 && (
            <table style={{ width: '100%', fontSize: 12, borderCollapse: 'collapse' }}>
              <thead>
                <tr style={{ textAlign: 'left', color: 'var(--color-text-muted)' }}>
                  <th style={{ padding: '4px 8px' }}>filename</th>
                  <th style={{ padding: '4px 8px' }}>split</th>
                  <th style={{ padding: '4px 8px' }}>disease</th>
                  <th style={{ padding: '4px 8px' }}>task</th>
                </tr>
              </thead>
              <tbody>
                {preview.labels_csv_preview.slice(0, 20).map((row, i) => (
                  <tr key={i} style={{ borderTop: '1px solid var(--color-border)' }}>
                    <td style={{ padding: '4px 8px' }}>{row.filename}</td>
                    <td style={{ padding: '4px 8px' }}>{row.split}</td>
                    <td style={{ padding: '4px 8px' }}>{row.disease}</td>
                    <td style={{ padding: '4px 8px' }}>{row.task}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
          {preview.labels_csv_preview.length > 20 && (
            <p style={{ fontSize: 11, color: 'var(--color-text-muted)', marginTop: 8 }}>
              +{preview.labels_csv_preview.length - 20}…
            </p>
          )}
        </div>
      )}

      {job && (
        <div className="card" style={{ padding: 16 }}>
          <div style={{ display: 'flex', gap: 8, alignItems: 'center', marginBottom: 8 }}>
            <span className={`badge ${job.status === 'completed' ? 'badge-kept' : job.status === 'failed' ? 'badge-removed' : 'badge-review'}`}>
              {job.status}
            </span>
            <span style={{ fontSize: 12, color: 'var(--color-text-muted)' }}>{job.layout}</span>
          </div>
          {job.status === 'completed' && (
            <div style={{ fontSize: 12 }}>
              <p><strong>{t('export.result_dir')}:</strong> <code>{job.export_dir}</code></p>
              <p>
                {t('export.classification')}: <strong>{job.classification_images}</strong> ·{' '}
                {t('export.detection')}: <strong>{job.detection_images}</strong> ·{' '}
                {t('export.skipped')}: <strong>{job.skipped}</strong>
              </p>
              {job.checksum && <p style={{ color: 'var(--color-text-muted)' }}>checksum: {job.checksum}</p>}
            </div>
          )}
          {job.status === 'failed' && (
            <p style={{ fontSize: 12, color: 'var(--color-danger, #e5484d)' }}>{job.error}</p>
          )}
          {job.status === 'running' && <p style={{ fontSize: 12, color: 'var(--color-text-muted)' }}>{t('export.running')}</p>}
        </div>
      )}
    </div>
  )
}