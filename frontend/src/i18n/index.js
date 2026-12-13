import { createI18n } from 'vue-i18n'
import languages from '../../../locales/languages.json'

const localeFiles = import.meta.glob('../../../locales/!(languages).json', { eager: true })

const messages = {}
const availableLocales = []

for (const path in localeFiles) {
  const key = path.match(/\/([^/]+)\.json$/)[1]
  if (languages[key]) {
    messages[key] = localeFiles[path].default
    availableLocales.push({ key, label: languages[key].label })
  }
}

const salvata = localStorage.getItem('locale')
const savedLocale = availableLocales.some(l => l.key === salvata) ? salvata : 'it'

const i18n = createI18n({
  legacy: false,
  locale: savedLocale,
  fallbackLocale: 'it',
  messages
})

export { availableLocales }
export default i18n
