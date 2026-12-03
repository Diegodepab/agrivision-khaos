import { useTranslation } from 'react-i18next'
import { DatasetSummary } from '../lib/api'

interface Props {
  datasets: string[]
  selected: string | null
  onSelect: (name: string) => void
  summary: DatasetSummary | null
}

export default function Sidebar({ datasets, selected, onSelect, summary }: Props) {
  const { t } = useTranslation()

  return (
    <div className="fade-in">
      <h3 style={{ fontSize: 12, textTransform: 'uppercase', letterSpacing: '0.06em', color: 'var(--color-text-muted)', marginBottom: 12 }}>
        {t('sidebar.datasets')}
      </h3>
      {datasets.length === 0 && <p style={{ color: 'var(--color-text-muted)', fontSize: 13 }}>{t('loading')}</p>}
      {datasets.map((name) => (
        <div
          key={name}
          className={`tree-item ${selected === name ? 'active' : ''}`}
          onClick={() => onSelect(name)}
        >
          <span>📁</span>
          <span className="tree-label">{name}</span>
        </div>
      ))}

      {summary && (
        <div style={{ marginTop: 24 }}>
          <h3 style={{ fontSize: 12, textTransform: 'uppercase', letterSpacing: '0.06em', color: 'var(--color-text-muted)', marginBottom: 8 }}>
            {t('sidebar.splits')}
          </h3>
          {Object.entries(summary.splits).map(([split, count]) => (
            <div key={split} className="tree-item">
              <span className="tree-label">{t(`sidebar.${split}`)}</span>
              <span className="tree-count">{count}</span>
            </div>
          ))}

          <h3 style={{ fontSize: 12, textTransform: 'uppercase', letterSpacing: '0.06em', color: 'var(--color-text-muted)', marginTop: 16, marginBottom: 8 }}>
            {t('sidebar.classes')}
          </h3>
          {Object.entries(summary.classes).slice(0, 20).map(([label, count]) => (
            <div key={label} className="tree-item">
              <span className="tree-label">{label}</span>
              <span className="tree-count">{count}</span>
            </div>
          ))}

          <h3 style={{ fontSize: 12, textTransform: 'uppercase', letterSpacing: '0.06em', color: 'var(--color-text-muted)', marginTop: 16, marginBottom: 8 }}>
            Estado
          </h3>
          <div className="tree-item"><span className="badge badge-kept">{t('status.kept')}</span><span className="tree-count">{summary.kept}</span></div>
          <div className="tree-item"><span className="badge badge-review">{t('status.review')}</span><span className="tree-count">{summary.review}</span></div>
          <div className="tree-item"><span className="badge badge-removed">{t('status.removed')}</span><span className="tree-count">{summary.removed}</span></div>
        </div>
      )}
    </div>
  )
}
