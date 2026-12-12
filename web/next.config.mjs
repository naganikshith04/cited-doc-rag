/** @type {import('next').NextConfig} */
const nextConfig = {
  reactStrictMode: true,
  // Only TypeScript routes are real; superseded .js stubs in app/ are ignored.
  pageExtensions: ["tsx", "ts"],
};

export default nextConfig;
