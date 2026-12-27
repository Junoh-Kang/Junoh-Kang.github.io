import type { AstroGlobal } from 'astro'
import type { CollectionEntry } from 'astro:content'
import rss from '@astrojs/rss'
import type { Root } from 'mdast'
import rehypeStringify from 'rehype-stringify'
import remarkParse from 'remark-parse'
import remarkRehype from 'remark-rehype'
import { unified } from 'unified'
import { visit } from 'unist-util-visit'

import { getListedBlogCollection, sortMDByDate } from 'astro-pure/server'
import config from 'virtual:config'

const EXTERNAL_URL = /^(?:[a-z][a-z0-9+.-]*:|\/\/)/i

const escapeXmlAttr = (value: string) =>
  value
    .replaceAll('&', '&amp;')
    .replaceAll('"', '&quot;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')

const resolveRssImageUrl = (rawUrl: string, publishDate: Date, site: URL): string => {
  const url = rawUrl.trim()
  if (!url || EXTERNAL_URL.test(url)) return url
  if (url.startsWith('/')) return new URL(url, site).href
  const stamp = publishDate.toISOString().slice(0, 10).replaceAll('-', '')
  return new URL(url, new URL(`/blog/post/${stamp}/`, site)).href
}

const buildCustomData = (post: CollectionEntry<'blog'>, site: URL): string | undefined => {
  const parts: string[] = []
  const rawHeroSrc =
    typeof post.data.heroImage?.src === 'string'
      ? post.data.heroImage.src
      : post.data.heroImage?.src?.src
  if (rawHeroSrc) {
    const heroUrl = resolveRssImageUrl(rawHeroSrc, post.data.publishDate, site)
    if (heroUrl) parts.push(`<h:img src="${escapeXmlAttr(heroUrl)}" />`)
  }
  if (post.data.updatedDate) {
    parts.push(`<atom:updated>${post.data.updatedDate.toISOString()}</atom:updated>`)
  }
  return parts.length ? parts.join('\n') : undefined
}

const renderContent = async (post: CollectionEntry<'blog'>, site: URL) => {
  function remarkReplaceImageLink() {
    return (tree: Root) => {
      visit(tree, 'image', (node) => {
        if (!node.url) return
        node.url = resolveRssImageUrl(node.url, post.data.publishDate, site)
      })
    }
  }

  const file = await unified()
    .use(remarkParse)
    .use(remarkReplaceImageLink)
    .use(remarkRehype)
    .use(rehypeStringify)
    .process(post.body ?? '')

  return String(file)
}

const GET = async (context: AstroGlobal) => {
  const allPostsByDate = sortMDByDate<'blog'>(await getListedBlogCollection())
  const siteUrl = context.site ?? new URL(import.meta.env.SITE)

  return rss({
    // Basic configs
    trailingSlash: false,
    xmlns: { h: 'http://www.w3.org/TR/html4/', atom: 'http://www.w3.org/2005/Atom' },
    stylesheet: '/scripts/pretty-feed-v3.xsl',

    // Contents
    title: config.title,
    description: config.description,
    site: siteUrl,
    items: await Promise.all(
      allPostsByDate.map(async (post) => ({
        pubDate: post.data.publishDate,
        link: `/blog/${post.id}`,
        // `pubDate` intentionally stays on `publishDate` so aggregators do not re-flow an
        // edited post as new. `atom:updated` lets readers that support it detect the edit.
        customData: buildCustomData(post, siteUrl),
        content: await renderContent(post, siteUrl),
        ...post.data
      }))
    )
  })
}

export { GET }
