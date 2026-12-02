// One-tap examples, so anyone can try the app without a packet in hand.

export type Example =
  | { label: string; kind: 'photo'; url: string }
  | { label: string; kind: 'text'; text: string }

// The photo is a real phone photo (public/examples); the lists are typical Indian labels.
export const EXAMPLES: Example[] = [
  { label: 'Brownie (photo)', kind: 'photo', url: '/examples/brownie.jpg' },
  { label: 'Curd', kind: 'text', text: 'Pasteurised toned milk, active lactic cultures' },
  { label: 'Mustard oil', kind: 'text', text: 'Mustard oil' },
  { label: 'Idli batter', kind: 'text', text: 'Rice, urad dal, salt, water' },
  {
    label: 'Chocolate milk',
    kind: 'text',
    text: 'Toned milk, sugar, cocoa solids, emulsifier (INS 322), stabiliser (INS 407), added flavour (vanilla)',
  },
]
