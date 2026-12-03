import { useTranslation } from 'react-i18next'
import { SampleDetail } from '../lib/api'

interface Props {
  sample: SampleDetail
}

export default function ImageViewer({ sample }: Props) {
  const { t } = useTranslation()

  const hasDetections = sample.task_type.includes('detection') && sample.detections.length > 0

  return (
    <div className="image-viewer fade-in">
      <img src={sample.image_url ?? ''} alt={sample.normalized_label} />
      {hasDetections &&
        sample.detections.map((det, i) => {
          const [x, y, w, h] = det.bbox
          return (
            <div
              key={i}
              className="bbox"
              style={{
                left: `${x * 100}%`,
                top: `${y * 100}%`,
                width: `${w * 100}%`,
                height: `${h * 100}%`,
              }}
            >
              <span className="bbox-label">{det.label}</span>
            </div>
          )
        })}
    </div>
  )
}
