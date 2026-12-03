import { useEffect, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { api, SampleDetail } from '../lib/api'

interface Props {
  datasetName: string
  sampleId: string
  onCuration: (status: 'kept' | 'review' | 'removed') => void
}

export default function Inspector({ datasetName, sampleId, onCuration }: Props) {
  const { t } = useTranslation()
  const [sample, setSample] = useState<SampleDetail | null>(null)
  const [loading, setLoading] = useState(false)

  useEffect(() => {
    setLoading(true)
    api.sampleDetail(datasetName, sampleId)
      .then(setSample)
      .catch((e) => console.error(e))
      .finally(() => setLoading(false))
  }, [datasetName, sampleId])

  if (loading || !sample) {
    return <p style={{ color: 'var(--color-text-muted)' }}>{t('loading')}</p>
  }

  return (
    <div className="fade-in">
      <h3 style={{ fontSize: 14, fontWeight: 700, marginBottom: 12 }}>{t('inspector.title')}</h3>

      <div style={{ marginBottom: 16 }}>
        <span className={`badge badge-${sample.curation.status}`} style={{ fontSize: 12 }}>
          {t(`status.${sample.curation.status}`)}
        </span>
        <span style={{ marginLeft: 8, fontSize: 12, color: 'var(--color-text-muted)' }}>
          {sample.curation.reason}
        </span>
      </div>

      <div style={{ display: 'flex', gap: 8, marginBottom: 20 }}>
        <button className="btn btn-success" onClick={() => onCuration('kept')}>✓ {t('actions.keep')}</button>
        <button className="btn btn-warning" onClick={() => onCuration('review')}>… {t('actions.review')}</button>
        <button className="btn btn-danger" onClick={() => onCuration('removed')}>✗ {t('actions.remove')}</button>
      </div>

      <h4 style={{ fontSize: 12, textTransform: 'uppercase', color: 'var(--color-text-muted)', marginBottom: 8 }}>
        {t('inspector.quality')}
      </h4>
      <table style={{ width: '100%', fontSize: 12, marginBottom: 16 }}>
        <tbody>
          <tr><td style={{ padding: '4px 0', color: 'var(--color-text-muted)' }}>{t('inspector.blur')}</td><td style={{ textAlign: 'right' }}>{sample.quality.blur_variance?.toFixed(1) ?? '—'}</td></tr>
          <tr><td style={{ padding: '4px 0', color: 'var(--color-text-muted)' }}>{t('inspector.brightness')}</td><td style={{ textAlign: 'right' }}>{sample.quality.brightness?.toFixed(1) ?? '—'}</td></tr>
          <tr><td style={{ padding: '4px 0', color: 'var(--color-text-muted)' }}>{t('inspector.ocr')}</td><td style={{ textAlign: 'right' }}>{sample.quality.ocr_watermark_detected ? '⚠️' : '✓'}</td></tr>
        </tbody>
      </table>

      {sample.detections.length > 0 && (
        <>
          <h4 style={{ fontSize: 12, textTransform: 'uppercase', color: 'var(--color-text-muted)', marginBottom: 8 }}>
            {t('inspector.detections')} ({sample.detections.length})
          </h4>
          <div style={{ maxHeight: 200, overflowY: 'auto', marginBottom: 16 }}>
            {sample.detections.map((det, i) => (
              <div key={i} style={{ fontSize: 12, padding: '4px 0', borderBottom: '1px solid var(--color-border)' }}>
                <strong>{det.label}</strong>
                <span style={{ color: 'var(--color-text-muted)', marginLeft: 8 }}>
                  [{det.bbox.map((v) => v.toFixed(2)).join(', ')}]
                </span>
              </div>
            ))}
          </div>
        </>
      )}

      <h4 style={{ fontSize: 12, textTransform: 'uppercase', color: 'var(--color-text-muted)', marginBottom: 8 }}>
        {t('inspector.source')}
      </h4>
      <div style={{ fontSize: 12 }}>
        <p>{sample.source_dataset || '—'}</p>
        <p style={{ color: 'var(--color-text-muted)' }}>{sample.source_license}</p>
        {sample.source_url && <a href={sample.source_url} target="_blank" rel="noreferrer" style={{ color: 'var(--color-accent)' }}>{sample.source_url}</a>}
      </div>
    </div>
  )
}
