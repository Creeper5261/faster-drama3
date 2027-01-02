// Blob handles are structured-cloned by IndexedDB. PCM is read only for playback/export.
export async function openHistory() {
  const db = await new Promise((resolve, reject) => {
    const r = indexedDB.open('fd3-takes', 1);
    r.onupgradeneeded = () => r.result.createObjectStore('takes', { keyPath: 'uid' });
    r.onsuccess = () => resolve(r.result);
    r.onerror = () => reject(r.error);
  });
  const records = await new Promise((resolve, reject) => {
    const req = db.transaction('takes').objectStore('takes').getAll();
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
  return {
    records,
    write(items, remove = false) {
      return new Promise((resolve, reject) => {
        const tx = db.transaction('takes', 'readwrite');
        tx.oncomplete = () => resolve();
        tx.onabort = () => reject(tx.error);
        const store = tx.objectStore('takes');
        for (const item of items)
          if (remove) store.delete(item.uid);
          else store.put(item);
      });
    },
  };
}
