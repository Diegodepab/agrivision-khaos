import { useTranslation } from 'react-i18next'
import { SampleSummary } from '../lib/api'

interface Props {
  samples: SampleSummary[]
  loading: boolean
  selected: string | null
  onSelect: (id: string) => void
  onCuration: (status: 'kept' | 'review' | 'removed') => void
}

export default function SampleGrid({ samples, loading, selected, onSelect, onCuration }: Props) {
  const { t } = useTranslation()

  if (loading) return <p style={{ color: 'var(--color-text-muted)' }}>{t('loading')}</p>
  if (samples.length === 0) return <p style={{ color: 'var(--color-text-muted)' }}>{t('empty')}</p>

  return (
    <div className="sample-grid fade-in">
      {samples.map((sample) => (
        <div
          key={sample.id}
          className={`sample-card ${selected === sample.id ? 'selected' : ''}`}
          onClick={() => onSelect(sample.id)}
        >
          <img
            src={`/api/datasets/${encodeURIComponent(sample.id)}/samples/${encodeURIComponent(sample.id)}/thumbnail`}
            alt={sample.normalized_label}
            loading="lazy"
            onError={(e) => { (e.target as HTMLImageElement).style.display = 'none' }}
          />
          <div className="sample-card-footer">
            <span style={{ fontSize: 11, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap', flex: 1 }}>
              {sample.normalized_label || sample.source_label}
            </span>
            <span className={`badge badge-${sample.curation_status}`}>
              {sample.curation_status === 'kept' ? '✓' : sample.curation_status === 'removed' ? '✗' : '…'}
            </span>
          </div>
        </div>
      ))}
    </div>
  )
}
