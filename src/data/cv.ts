// Typed access to cv.json, which is generated from cv/
// (`make -C cv publish-site`). Edit the CV there, not here.
import raw from './cv.json'

export type Detail = string | { label: string; url?: string }

export type CvItem = {
  id?: string
  title: string
  authors?: string[]
  venue?: string
  institution?: string
  organization?: string
  location?: string
  date?: string
  year?: string | number
  url?: string
  links?: { label: string; url: string }[]
  award?: string
  /** Shown under Selected Publications on the home page (cv/sections/publications.yml). */
  selected?: boolean
  details?: Detail[]
}

type Section = { id: string; title: string; note?: string; items: CvItem[] }

const sections = raw.sections as Section[]

export function cvSection(id: string): CvItem[] {
  return sections.find((s) => s.id === id)?.items ?? []
}

export const detailText = (d: Detail) => (typeof d === 'string' ? d : d.label)

// 'Mar 2022 - present' -> 'Mar 2022 – present'
export const dash = (s?: string | number) => String(s ?? '').replace(/\s-\s/g, ' – ')

export const publications = cvSection('publications')
export const education = cvSection('education')
export const experience = cvSection('experience')
export const experienceTitle = sections.find((s) => s.id === 'experience')!.title
export const honors = cvSection('honors')
export const talks = cvSection('talks') as (CvItem & { talk?: string })[]
export const currentResearch = cvSection('current_research')
export const service = cvSection('service') as (CvItem & { role?: string; venues?: string[] })[]

const ME = 'Junoh Kang'

// Include authors who share first authorship in the leading equal-contribution group.
export function authorRole(pub: CvItem): string {
  const authors = pub.authors ?? []
  const i = authors.findIndex((a) => a.replace(/\*$/, '') === ME)
  const sharesFirst = i > 0 && authors.slice(0, i + 1).every((a) => a.endsWith('*'))
  return i === 0 || sharesFirst ? '1st author' : ''
}
