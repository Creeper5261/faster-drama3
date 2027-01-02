export interface Clip {
  value: string
  dataset: Record<string,string>
}
export interface Controls {
  info: (item: Clip) => {label: string, words: string}
  listen: (item: Clip, edit?: boolean) => void
  favorite: (item: Clip, button: HTMLButtonElement) => void
  hooks: {
    toggle: (id: string) => void
    use: (item: Clip) => void
    sync: (row: HTMLElement) => void
  }
}
