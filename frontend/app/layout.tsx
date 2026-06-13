import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "NYC Taxi Demand Intelligence",
  description: "Surge pricing analytics and demand forecasting on the NYC TLC 2015 yellow taxi dataset.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
