'use strict';
/* 라이브러리·모델은 한 번 받으면 기기에 보관(버전이 주소에 있음), 앱 파일은 항상 새것을 먼저 받고 오프라인일 때만 보관본을 쓴다 */
const LIB = 'lib-1', APP = 'app-1';
const isLib = u => /^https:\/\/(cdn\.jsdelivr\.net|unpkg\.com)\/(npm\/)?@mediapipe\//.test(u) || u.startsWith('https://storage.googleapis.com/mediapipe-models/');

self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', e => e.waitUntil((async () => {
  for (const k of await caches.keys()) if (k !== LIB && k !== APP) await caches.delete(k);
  await clients.claim();
})()));
self.addEventListener('fetch', e => {
  const { url, method } = e.request; if (method !== 'GET') return;
  if (isLib(url)) e.respondWith((async () => {
    const c = await caches.open(LIB), hit = await c.match(url); if (hit) return hit;
    const r = await fetch(url, { mode: 'cors', credentials: 'omit' }); if (r.ok) await c.put(url, r.clone()).catch(() => {});
    return r;
  })());
  else if (new URL(url).origin === location.origin) e.respondWith((async () => {
    const c = await caches.open(APP);
    try { const r = await fetch(e.request); if (r.ok) c.put(url, r.clone()).catch(() => {}); return r; }
    catch (err) { const hit = await c.match(url); if (hit) return hit; throw err; }
  })());
});
