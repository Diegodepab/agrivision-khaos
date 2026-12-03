import { useTranslation } from 'react-i18next'
import { Filters } from '../hooks/useDataset'

interface Props {
  filters: Filters
  onChange: (filters: Filters) => void
}

export default function Toolbar({ filters, onChange }: Props) {
  const { t } = useTranslation()

  const set = (key: keyof Filters, value: string) => onChange({ ...filters, [key]: value || undefined })

  return (
    <div className="toolbar fade-in">
      <input
        className="input"
        style={{ maxWidth: 240 }}
        placeholder={t('toolbar.search')}
        value={filters.search ?? ''}
        onChange={(e) => set('search', e.target.value)}
      />
      <select className="select" style={{ maxWidth: 140 }} value={filters.status ?? ''} onChange={(e) => set('status', e.target.value)}>
        <option value="">{t('toolbar.all')}</option>
        <option value="kept">{t('status.kept')}</option>
        <option value="review">{t('status.review')}</option>
        <option value="removed">{t('status.removed')}</option>
      </select>
      <select className="select" style={{ maxWidth: 140 }} value={filters.split ?? ''} onChange={(e) => set('split', e.target.value)}>
        <option value="">{t('toolbar.filter_split')}</option>
        <option value="train">{t('sidebar.train')}</option>
        <option value="val">{t('sidebar.val')}</option>
        <option value="test">{t('sidebar.test')}</option>
      </select>
      <select className="select" style={{ maxWidth: 160 }} value={filters.task_type ?? ''} onChange={(e) => set('task_type', e.target.value)}>
        <option value="">{t('toolbar.filter_task')}</option>
        <option value="classification">{t('task.classification')}</option>
        <option value="detection">{t('task.detection')}</option>
        <option value="unlabeled">{t('task.unlabeled')}</option>
      </select>
      <button className="btn btn-ghost" onClick={() => onChange({})}>{t('actions.cancel')}</button>
    </div>
  )
}
