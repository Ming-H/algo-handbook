// 由 starlightRoute.id（volX/chYY/slug）解析图鉴页头/面包屑/上下页所需的全部元信息。
// 数据源：scripts/gen-sidebar.mjs 生成的 sidebar 树（卷 → 章 → 节）。
import { sidebar } from '../../sidebar.generated.mjs';

const VOL_ROMAN = ['Ⅰ', 'Ⅱ', 'Ⅲ'];
const CH_ROMAN = ['Ⅰ', 'Ⅱ', 'Ⅲ', 'Ⅳ', 'Ⅴ', 'Ⅵ', 'Ⅶ', 'Ⅷ', 'Ⅸ', 'Ⅹ'];

// 卷目录名 → 短名（去「第N卷 · 」前缀）
function volParts(label) {
  const m = label.match(/^第([一二三四五六七八九十]+)卷\s*·\s*(.+)$/);
  return m ? { short: m[2].trim(), label } : { short: label, label };
}

export function tree() {
  return sidebar.map((vol, vi) => ({
    label: vol.label,
    short: volParts(vol.label).short,
    roman: VOL_ROMAN[vi] || String(vi + 1),
    chapters: vol.items.map((ch) => {
      const cm = ch.label.match(/^第(\d+)章\s*(.*)$/);
      const sections = ch.items.filter((it) => it.label !== '章导读');
      return {
        label: ch.label,
        no: cm ? +cm[1] : 0,
        short: cm ? cm[2].trim() : ch.label,
        roman: cm ? CH_ROMAN[+cm[1] - 1] || cm[1] : '',
        slug: `${ch.items[0].slug}/`,
        sections,
      };
    }),
  }));
}

/**
 * resolve('vol2-algorithms/ch04-llm/02-rag') →
 *   { kind:'section', no:'2', badge:'kn', badgeText:'知识页 · 第二卷', volLabel, volShort, chLabel,
 *     chShort, chSlug, secLabel, secSlug, tags, count }
 * resolve('vol2-algorithms/ch04-llm') → { kind:'chapter', no:'Ⅳ', badge:'ch', … }
 * resolve('') → { kind:'home' }；其余（about/404）→ { kind:'other' }
 */
export function resolve(id = '') {
  const T = tree();
  const parts = id.split('/').filter(Boolean);
  const base = { volLabel: '', volShort: '', chLabel: '', chShort: '', chSlug: '', tags: '', count: 0 };

  if (parts.length === 0) return { ...base, kind: 'home', no: '◆', badge: 'ch', badgeText: '全站地图' };
  if (parts[0] === '404') return { ...base, kind: 'other', no: '404', badge: 'ch', badgeText: '404' };

  const vol = T.find((v) => parts[0] && v.chapters.some((c) => c.slug.startsWith(parts[0] + '/')));
  if (!vol) return { ...base, kind: 'other', no: '◆', badge: 'ch', badgeText: '关于页' };

  const ch = vol.chapters.find((c) => c.slug.startsWith(parts[0] + '/' + (parts[1] || '') + '/'));
  const vb = { ...base, volLabel: vol.label, volShort: vol.short, chLabel: ch?.label || '', chShort: ch?.short || '', chSlug: ch?.slug || '', count: ch?.sections.length || 0 };

  if (!ch || parts.length === 2) {
    return { ...vb, kind: 'chapter', no: ch?.roman || '', badge: 'ch', badgeText: `章节页 · ${vol.label}`, tags: `${ch?.short || ''} · ${ch?.sections.length || 0} 节` };
  }

  const secSlug = parts.join('/');
  const sec = ch.sections.find((s) => s.slug === secSlug);
  const num = (parts[2].match(/^(\d+)/) || [])[1];
  const isMethod = vol === T[2];
  return {
    ...vb,
    kind: 'section',
    no: num ? String(+num) : '§',
    badge: isMethod ? 'mth' : 'kn',
    badgeText: `${isMethod ? '方法页' : '知识页'} · ${vol.label}`,
    secLabel: sec?.label || '',
    secSlug,
    tags: ch.short,
  };
}

export { VOL_ROMAN, CH_ROMAN };
