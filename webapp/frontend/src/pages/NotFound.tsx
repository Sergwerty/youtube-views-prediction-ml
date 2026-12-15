import { Link } from 'react-router-dom'

export default function NotFound() {
  return (
    <div className="mx-auto max-w-[1280px] px-4 py-24 md:px-6 lg:px-8">
      <h1 className="text-4xl font-semibold">This page does not exist.</h1>
      <p className="mt-3 text-lg text-muted">The address may be mistyped.</p>
      <Link to="/" className="btn-primary mt-8">Test your video</Link>
    </div>
  )
}
