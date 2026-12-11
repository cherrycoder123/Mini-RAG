/** @type {import('next').NextConfig} */
const configuredBackendOrigin = (
  process.env.NEXT_PUBLIC_API_BASE_URL ||
  process.env.NEXT_PUBLIC_API_URL ||
  ''
).replace(/\/+$/, '');
const backendOrigin =
  configuredBackendOrigin ||
  (process.env.NODE_ENV === 'development' ? 'http://localhost:8000' : null);

const nextConfig = {
  reactStrictMode: true,
  async rewrites() {
    if (!backendOrigin) return [];

    return [{
      source: '/api/backend/:path*',
      destination: `${backendOrigin}/:path*`,
    }];
  },
};

module.exports = nextConfig;