# BolsaPix iPhone — Commerce 1.0 (demo)
Frontend isolado, sem dependências externas. Nenhuma integração financeira, fornecedor, autenticação ou pedido real. Dados fictícios, persistência local no navegador. O painel é público e apenas demonstrativo. Não usar em produção.

## Teste local
Na raiz do repositório: `python3 -m http.server 8080 --bind 127.0.0.1 --directory commerce-pwa`
Abra http://localhost:8080. Teste catálogo, participação, pedidos, painel e modo offline após primeira visita. Instalação depende do navegador; ícones PNG e testes em dispositivos ainda pendentes.

## Próximas etapas
Backend separado, autenticação e autorização, fornecedores validados, estoque, pedidos, auditoria, cálculo fiscal e integração de pagamentos em sandbox. Nenhum deploy automático. Domínio futuro sugerido: bolsapix.tandi.tech.
