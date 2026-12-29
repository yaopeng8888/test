import { useEffect, useState } from 'react'

type Props = {
  view: 'timeline' | 'labels' | 'prep' | 'train' | 'settings'
  onChange: (v: 'timeline' | 'labels' | 'prep' | 'train' | 'settings') => void
  engine: string
}

const ITEMS = [
  { id: 'timeline' as const, icon: '🎬', label: '时间线' },
  { id: 'labels' as const, icon: '📝', label: '文本标注' },
  { id: 'prep' as const, icon: '🧰', label: '工程准备' },
  { id: 'train' as const, icon: '🧠', label: '模型训练' },
  { id: 'settings' as const, icon: '⚙', label: '设置' },
]

export default function WorkspaceRail({ view, onChange, engine }: Props) {
  return (
    <nav className="rail">
      <div className="rail-logo">VS</div>
      {ITEMS.map((it) => (
        <button
          key={it.id}
          className={`rail-item ${view === it.id ? 'active' : ''}`}
          onClick={() => onChange(it.id)}
          title={it.label}
        >
          <span className="rail-icon">{it.icon}</span>
          <span className="rail-label">{it.label}</span>
        </button>
      ))}
      <div className="rail-bottom">
        <span className={`dot ${engine === 'gpt-sovits' ? 'ok' : engine === 'mock' ? 'warn' : 'err'}`} />
      </div>
    </nav>
  )
}
