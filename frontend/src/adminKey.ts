/** Session-scoped admin key storage shared by the Admin tab and the Ask-tab upload box. */
export const ADMIN_KEY_STORAGE_KEY = 'campus-rag-admin-key';

export function readStoredAdminKey(): string {
  try {
    return window.sessionStorage.getItem(ADMIN_KEY_STORAGE_KEY) ?? '';
  } catch {
    return '';
  }
}

export function storeAdminKey(value: string) {
  try {
    if (value) window.sessionStorage.setItem(ADMIN_KEY_STORAGE_KEY, value);
    else window.sessionStorage.removeItem(ADMIN_KEY_STORAGE_KEY);
  } catch {
    // sessionStorage can be disabled; the key still works for this page view.
  }
}
