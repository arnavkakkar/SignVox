import { BrowserRouter, Routes, Route } from "react-router-dom";
import Home from "./pages/Home";
import Recognition from "./pages/Recognition";

export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route path="/" element={<Home />} />
        <Route path="/recognize" element={<Recognition />} />
      </Routes>
    </BrowserRouter>
  );
}
