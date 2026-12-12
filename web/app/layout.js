import "./globals.css";

export const metadata = {
  title: "Assay · cited answers",
  description: "Ask your documents. Every claim is checked against the text it cites.",
};

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
