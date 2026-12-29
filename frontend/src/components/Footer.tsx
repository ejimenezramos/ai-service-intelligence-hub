export function Footer() {
  return (
    <footer className="footer">
      <div className="sheet-inner flex flex-wrap items-end justify-between gap-x-12 gap-y-8">
        <div>
          <p className="font-display text-5xl leading-[0.9] font-black uppercase sm:text-7xl">
            AI Service Intelligence Hub
          </p>
          <p className="mt-4 text-lg">
            Designed and built by <b>Elena Jimenez</b>
          </p>
        </div>
        <nav aria-label="Creator links" className="flex gap-3">
          <a
            className="footer-link"
            href="https://www.linkedin.com/in/ejimenezramos"
            target="_blank"
            rel="noopener noreferrer"
            aria-label="Elena Jimenez on LinkedIn"
          >
            LinkedIn
          </a>
          <a
            className="footer-link"
            href="https://github.com/ejimenezramos/ai-service-intelligence-hub"
            target="_blank"
            rel="noopener noreferrer"
            aria-label="Source code on GitHub"
          >
            GitHub
          </a>
        </nav>
      </div>
    </footer>
  )
}
