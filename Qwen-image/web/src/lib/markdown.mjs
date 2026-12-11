import { contentRoot, resolveContentLink } from './catalog.mjs';

export function readableMarkdown({ base = '/' } = {}) {
  const root = contentRoot.replaceAll('\\', '/').replace(/\/$/, '');
  return (tree, file) => {
    if (tree.children[0]?.type === 'heading' && tree.children[0].depth === 1) tree.children.shift();
    const source = String(file.path || file.history?.[0] || '').replaceAll('\\', '/');
    const relative = source.toLowerCase().startsWith(root.toLowerCase() + '/') ? source.slice(root.length + 1) : source;
    const walk = (node) => {
      if (node.type === 'paragraph' && node.children?.length === 1 && node.children[0].type === 'image') {
        node.data = { ...node.data, hName: 'figure' };
        node.children.push({ type: 'paragraph', data: { hName: 'figcaption' }, children: [{ type: 'text', value: node.children[0].alt || '' }] });
      }
      if (node.type === 'link' || node.type === 'image') node.url = resolveContentLink(relative, node.url, base, node.type === 'image');
      if (node.type === 'image') node.data = { ...node.data, hProperties: { loading: 'lazy', decoding: 'async' } };
      node.children?.forEach(walk);
    };
    walk(tree);
  };
}

export function chineseFootnotes() {
  return (tree) => {
    const walk = (node) => {
      if (node.type === 'element' && node.properties?.id === 'footnote-label') node.children = [{ type: 'text', value: '注释与来源' }];
      node.children?.forEach(walk);
    };
    walk(tree);
  };
}
