import type { MetadataRoute } from "next";

export default function manifest(): MetadataRoute.Manifest {
  return {
    name: "ModelForge AI Studio",
    short_name: "ModelForge",
    description: "LLM fine-tuning, dataset inspection, and inference studio",
    start_url: "/",
    display: "standalone",
    background_color: "#020617",
    theme_color: "#06b6d4",
  };
}
