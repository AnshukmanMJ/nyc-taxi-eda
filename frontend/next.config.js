/** @type {import('next').NextConfig} */
const nextConfig = {
  output: "export",   // static export for GitHub Pages / Netlify
  images: { unoptimized: true },
};

module.exports = nextConfig;
