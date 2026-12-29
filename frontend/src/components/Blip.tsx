import type { Ref } from 'react'

export type Mood = 'idle' | 'alert' | 'busy' | 'happy' | 'oops'

const MOUTHS: Record<Mood, string> = {
  idle: 'M144 176q16 12 32 0',
  alert: 'M150 172a10 11 0 1 0 20 0a10 11 0 1 0-20 0z',
  busy: 'M148 178h24',
  happy: 'M138 170q22 28 44 0z',
  oops: 'M142 182q9-10 18 0t18 0',
}

/** The siren that keeps an eye on incidents. Decorative: the text next to it carries the meaning. */
export function Blip({
  mood = 'idle',
  className = '',
  ref,
}: {
  mood?: Mood
  className?: string
  ref?: Ref<SVGSVGElement>
}) {
  const solid = mood === 'alert' || mood === 'happy'
  return (
    <svg
      ref={ref}
      viewBox="0 0 320 290"
      className={`blip blip-${mood} ${className}`}
      aria-hidden="true"
      focusable="false"
    >
      <g className="blip-beams">
        <path d="M160 140 -150 30v220z" />
        <path d="M160 140 470 30v220z" />
      </g>
      <g className="blip-body">
        <path d="M66 222v-68a94 94 0 0 1 188 0v68z" className="blip-dome" />
        <path d="M92 208v-52a68 68 0 0 1 22-50" className="blip-shine" />
        <g className="blip-face">
          <g className="blip-eyes">
            <ellipse cx="131" cy="140" rx="21" ry="23" fill="#fff" />
            <ellipse cx="189" cy="140" rx="21" ry="23" fill="#fff" />
            <g className="blip-pupils">
              <circle cx="133" cy="141" r="10" fill="#12103a" />
              <circle cx="187" cy="141" r="10" fill="#12103a" />
              <circle cx="137" cy="137" r="3.2" fill="#fff" />
              <circle cx="191" cy="137" r="3.2" fill="#fff" />
            </g>
          </g>
          <path
            d={MOUTHS[mood]}
            fill={solid ? '#12103a' : 'none'}
            stroke="#12103a"
            strokeWidth="6"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        </g>
        {mood === 'oops' && <path d="M236 98q16 22 0 30q-16-8 0-30z" className="blip-drop" />}
      </g>
      <rect x="44" y="216" width="232" height="34" rx="12" className="blip-collar" />
      <rect x="26" y="246" width="268" height="36" rx="14" className="blip-base" />
      <g className="blip-leds">
        <circle cx="136" cy="264" r="5" />
        <circle cx="160" cy="264" r="5" />
        <circle cx="184" cy="264" r="5" />
      </g>
    </svg>
  )
}
