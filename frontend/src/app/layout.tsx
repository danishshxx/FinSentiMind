import type { Metadata } from "next";
import "../styles.css";

export const metadata: Metadata = {
  title: "FinSentiMind — Research Workstation",
  description: "FinSentiMind local, read-only equity research workstation",
  icons: { icon: "/favicon.svg" },
};

export default function RootLayout({
  children,
}: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
